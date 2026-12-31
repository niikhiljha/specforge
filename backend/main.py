"""FastAPI backend for SpecForge (local / self-hosted use).

Run:  uvicorn backend.main:app --reload
The deployed site uses api/plan.py (Vercel serverless) with the same engine.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .engine import plan

app = FastAPI(title="SpecForge", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
                   allow_headers=["*"])


class PlanRequest(BaseModel):
    target_ms_per_token: float = Field(default=40.0, gt=0)
    draft_ms_per_token: float = Field(default=4.0, ge=0)
    verify_overhead_ms: float = Field(default=2.0, ge=0)
    alpha: float = Field(default=0.75, ge=0, le=1)
    gamma: int = Field(default=5, ge=1, le=16)
    output_tokens_per_request: float = Field(default=800, gt=0)
    requests_per_day: float = Field(default=20000, ge=0)
    gpu_cost_per_hour: float = Field(default=2.5, ge=0)


@app.get("/health")
def health():
    return {"status": "ok", "service": "specforge"}


@app.post("/plan")
def plan_endpoint(req: PlanRequest):
    try:
        return plan(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
