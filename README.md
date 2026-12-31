# SpecForge

**Live: https://specforge-rho.vercel.app**

**AI ko tez jawab dene ka jugaad chalega ya nahi, pehle jaan lo.**

Maan lo tumhare paas ek coding chatbot hai jo ek jawab dene me lagbhag 34
second leta hai. Ek chhota helper AI uske agle shabd guess karke de, to wahi
jawab lagbhag 13 second me aa sakta hai — lekin sirf tab, jab guesses aksar
sahi niklein. SpecForge tumhare numbers se bata deta hai ki ye jugaad
(speculative decoding) tumhare kaam ka hai ya nahi, kitna tez karega, aur
kahan tootega. Live page par ek click me example chalta hai — kuch type nahi
karna.

## What it computes

- **Expected tokens per step** `E = (1 − α^(γ+1)) / (1 − α)` — the standard
  speculative-decoding result (the +1 is the bonus token the target always
  emits). Accepted vs wasted draft tokens, full-accept probability.
- **Real speedup** vs plain decoding: `E × target_ms / (γ × draft_ms +
  target_ms + verify_overhead)`, plus tokens/sec and seconds per request.
- **Optimal draft length γ** from a 1–16 sweep — longer guesses waste more.
- **Break-even acceptance rate**, and the α needed for 1.5× and 2×, solved by
  bisection to 1e-9. If no α can save the setup, it says so plainly.
- **Money**: cost per 1M tokens, GPU-hours/day and monthly saving at your
  request volume and GPU price.
- **Sensitivity table**: speedup across α = 0.30–0.95, with the best γ at each.
- Five presets (coding, chat, summarisation, creative writing, and the
  slow-draft trap), editable inputs, randomiser, share links that restore the
  exact inputs, JSON/CSV/Markdown export, copyable report and Python snippet,
  and a server cross-check button.

Assumptions, stated plainly: acceptance is i.i.d. per token, and one
verification pass over γ+1 positions costs about one plain decode step plus an
editable overhead. Measure α on your own traffic — it decides everything.

## Architecture

One engine, three runtimes — identical results, verified by parity tests:

- `index.html` — the whole UI plus the engine in vanilla JS (no build step)
- `api/plan.py` — Vercel serverless function (`POST /api/plan`)
- `backend/engine.py` + `backend/main.py` — the same engine behind FastAPI

```bash
pip install -r requirements.txt
uvicorn backend.main:app --reload   # POST /plan, GET /health
python -m pytest tests/ -q          # 21 tests
```

## API

```bash
curl -X POST https://specforge-rho.vercel.app/api/plan \
  -H 'Content-Type: application/json' \
  -d '{"alpha":0.82,"gamma":6,"target_ms_per_token":38,
       "draft_ms_per_token":3,"verify_overhead_ms":2}'
```

Built by **Nikhil Kumar Jha**, Software Engineer — Python, FastAPI, LangGraph,
Graph RAG, MCP and AWS. MIT licensed.
