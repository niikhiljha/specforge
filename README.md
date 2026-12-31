# SpecForge

**Live: https://specforge-rho.vercel.app**

**Will a small helper model make your AI faster? Find out first.**

Imagine you have a coding chatbot that takes about 34 seconds to write one
answer. With a small helper guessing its next words, the same answer could
take about 13 seconds. That only works if the guesses are right most of the
time. SpecForge uses your numbers to show if this trick (speculative
decoding) will help you, how much faster it gets and where it breaks. The
live page runs the example with one click. Nothing to type.

## What it computes

- **Expected tokens per step** `E = (1 − α^(γ+1)) / (1 − α)`. The standard
  speculative-decoding result (the +1 is the bonus token the target always
  emits). Accepted vs wasted draft tokens, full-accept probability.
- **Real speedup** vs plain decoding: `E × target_ms / (γ × draft_ms +
  target_ms + verify_overhead)`, plus tokens/sec and seconds per request.
- **Optimal draft length γ** from a 1 to 16 sweep. Longer guesses waste more.
- **Break-even acceptance rate** and the α needed for 1.5× and 2×, solved by
  bisection to 1e-9. If no α can save the setup, it says so plainly.
- **Money**: cost per 1M tokens, GPU-hours/day and monthly saving at your
  request volume and GPU price.
- **Sensitivity table**: speedup across α = 0.30 to 0.95, with the best γ at each.
- Five presets (coding, chat, summarisation, creative writing and the
  slow-draft trap), editable inputs, randomiser, share links that restore the
  exact inputs, JSON/CSV/Markdown export, copyable report, Python snippet and a server cross-check button.

Assumptions, stated plainly: acceptance is i.i.d. per token and one
verification pass over γ+1 positions costs about one plain decode step plus an
editable overhead. Measure α on your own traffic. It decides everything.

## Architecture

One engine in three runtimes. Identical results, verified by parity tests:

- `index.html`: the whole UI plus the engine in vanilla JS (no build step)
- `api/plan.py`: Vercel serverless function (`POST /api/plan`)
- `backend/engine.py` + `backend/main.py`: the same engine behind FastAPI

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

Built by **Nikhil Kumar Jha**, Software Engineer. Python, FastAPI, LangGraph,
Graph RAG, MCP and AWS. MIT licensed.
