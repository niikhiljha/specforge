"""SpecForge engine — speculative decoding planner.

A small draft model guesses the next ``gamma`` tokens; the big target model
verifies all of them in one parallel forward pass. Accepted guesses are free
speed; rejected guesses are wasted draft work. This engine computes, from
measured latencies and the per-token acceptance rate ``alpha``:

- expected tokens per verification step  E = (1 - alpha^(gamma+1)) / (1 - alpha)
  (the +1 is the bonus token the target always emits; E = gamma+1 at alpha=1)
- step time = gamma * draft_ms + target_ms + verify_overhead_ms
- speedup vs plain autoregressive decoding, tokens/sec, cost per 1M tokens
- the optimal gamma (sweep 1..16), the break-even alpha where speedup = 1,
  and the alpha needed for a 1.5x speedup (bisection, exact to 1e-9)
- wasted draft tokens, full-accept probability, capacity per GPU-day

Assumptions, stated plainly: acceptance is i.i.d. per token (the standard
Leviathan et al. model), and one target verification pass over gamma+1
positions costs about one plain decode step plus a fixed overhead you can
edit. Measure alpha on your own traffic — it decides everything.

The same engine runs in the browser (index.html), in the Vercel serverless
function (api/plan.py) and behind the FastAPI backend (backend/main.py).
"""

MAX_GAMMA = 16


def _expected_tokens(alpha, gamma):
    if alpha >= 1.0:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def _step(alpha, gamma, target_ms, draft_ms, overhead_ms):
    tokens = _expected_tokens(alpha, gamma)
    step_ms = gamma * draft_ms + target_ms + overhead_ms
    speedup = tokens * target_ms / step_ms
    return {
        "gamma": gamma,
        "expected_tokens": tokens,
        "accepted_draft_tokens": tokens - 1.0,
        "wasted_draft_tokens": gamma - (tokens - 1.0),
        "step_ms": step_ms,
        "speedup": speedup,
        "tokens_per_sec": tokens / step_ms * 1000.0,
        "full_accept_prob": alpha ** gamma,
    }


def _alpha_for_speedup(target_speedup, gamma, target_ms, draft_ms, overhead_ms):
    """Smallest alpha in [0,1] reaching target_speedup, or None if unreachable."""
    def speedup_at(a):
        return _step(a, gamma, target_ms, draft_ms, overhead_ms)["speedup"]
    if speedup_at(1.0) < target_speedup:
        return None
    if speedup_at(0.0) >= target_speedup:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if speedup_at(mid) < target_speedup:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _validate(payload):
    if not isinstance(payload, dict):
        raise ValueError("payload must be an object")
    def num(key, default):
        v = payload.get(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{key} must be a number")
        return float(v)
    target_ms = num("target_ms_per_token", 40.0)
    draft_ms = num("draft_ms_per_token", 4.0)
    overhead_ms = num("verify_overhead_ms", 2.0)
    alpha = num("alpha", 0.75)
    gamma_raw = payload.get("gamma", 5)
    if isinstance(gamma_raw, bool) or not isinstance(gamma_raw, (int, float)):
        raise ValueError("gamma must be a number")
    gamma = int(gamma_raw)
    output_tokens = num("output_tokens_per_request", 800)
    requests_per_day = num("requests_per_day", 20000)
    gpu_cost = num("gpu_cost_per_hour", 2.5)
    if target_ms <= 0:
        raise ValueError("target_ms_per_token must be positive")
    if draft_ms < 0:
        raise ValueError("draft_ms_per_token cannot be negative")
    if overhead_ms < 0:
        raise ValueError("verify_overhead_ms cannot be negative")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if not 1 <= gamma <= MAX_GAMMA:
        raise ValueError(f"gamma must be between 1 and {MAX_GAMMA}")
    if output_tokens <= 0:
        raise ValueError("output_tokens_per_request must be positive")
    if requests_per_day < 0:
        raise ValueError("requests_per_day cannot be negative")
    if gpu_cost < 0:
        raise ValueError("gpu_cost_per_hour cannot be negative")
    return {
        "target_ms_per_token": target_ms,
        "draft_ms_per_token": draft_ms,
        "verify_overhead_ms": overhead_ms,
        "alpha": alpha,
        "gamma": gamma,
        "output_tokens_per_request": output_tokens,
        "requests_per_day": requests_per_day,
        "gpu_cost_per_hour": gpu_cost,
    }


def plan(payload):
    p = _validate(payload)
    t, d, oh, alpha, gamma = (p["target_ms_per_token"], p["draft_ms_per_token"],
                              p["verify_overhead_ms"], p["alpha"], p["gamma"])
    chosen = _step(alpha, gamma, t, d, oh)
    sweep = [_step(alpha, g, t, d, oh) for g in range(1, MAX_GAMMA + 1)]
    optimal = max(sweep, key=lambda s: (s["speedup"], -s["gamma"]))

    baseline_tps = 1000.0 / t
    cost_per_million = lambda tps: (p["gpu_cost_per_hour"] / 3600.0) / tps * 1e6 if tps > 0 else 0.0
    base_cost = cost_per_million(baseline_tps)
    spec_cost = cost_per_million(chosen["tokens_per_sec"])
    opt_cost = cost_per_million(optimal["tokens_per_sec"])

    out_tokens = p["output_tokens_per_request"]
    base_req_s = out_tokens * t / 1000.0
    spec_req_s = out_tokens / chosen["tokens_per_sec"]
    daily_tokens = out_tokens * p["requests_per_day"]
    gpu_hours_base = daily_tokens / baseline_tps / 3600.0
    gpu_hours_spec = daily_tokens / chosen["tokens_per_sec"] / 3600.0
    monthly_saving = (gpu_hours_base - gpu_hours_spec) * p["gpu_cost_per_hour"] * 30.0

    sensitivity = []
    for i in range(14):
        a = round(0.30 + 0.05 * i, 2)
        row = _step(a, gamma, t, d, oh)
        best = max((_step(a, g, t, d, oh) for g in range(1, MAX_GAMMA + 1)),
                   key=lambda s: (s["speedup"], -s["gamma"]))
        sensitivity.append({
            "alpha": a,
            "speedup_at_gamma": row["speedup"],
            "expected_tokens": row["expected_tokens"],
            "optimal_gamma": best["gamma"],
            "optimal_speedup": best["speedup"],
        })

    speedup = chosen["speedup"]
    if speedup >= 1.3:
        verdict = "worth_it"
    elif speedup >= 1.05:
        verdict = "marginal"
    elif speedup > 1.0:
        verdict = "barely"
    else:
        verdict = "skip"

    return {
        "inputs": p,
        "cost_ratio_draft_over_target": d / t,
        "baseline_tokens_per_sec": baseline_tps,
        "chosen": chosen,
        "optimal": optimal,
        "sweep": sweep,
        "sensitivity": sensitivity,
        "break_even_alpha": _alpha_for_speedup(1.0, gamma, t, d, oh),
        "alpha_for_1_5x": _alpha_for_speedup(1.5, gamma, t, d, oh),
        "alpha_for_2x": _alpha_for_speedup(2.0, gamma, t, d, oh),
        "cost_per_million_baseline": base_cost,
        "cost_per_million_speculative": spec_cost,
        "cost_per_million_optimal": opt_cost,
        "request_seconds_baseline": base_req_s,
        "request_seconds_speculative": spec_req_s,
        "expected_steps_per_request": out_tokens / chosen["expected_tokens"],
        "gpu_hours_per_day_baseline": gpu_hours_base,
        "gpu_hours_per_day_speculative": gpu_hours_spec,
        "monthly_saving_usd": monthly_saving,
        "verdict": verdict,
    }


# --- Vercel serverless handler (same engine as backend/engine.py) ---
import json as _json
from http.server import BaseHTTPRequestHandler


class handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = _json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"status": "ok", "service": "specforge",
                         "usage": "POST a plan payload to this endpoint"})

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            payload = _json.loads(self.rfile.read(length) or b"{}")
            self._send(200, plan(payload))
        except ValueError as exc:
            self._send(422, {"error": str(exc)})
        except Exception as exc:  # malformed JSON etc.
            self._send(400, {"error": f"bad request: {exc}"})
