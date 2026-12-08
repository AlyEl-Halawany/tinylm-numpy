"""HTTP front end for the inference engine.

Two endpoints that matter: `POST /generate` and `GET /healthz`, plus `GET /stats`
for the batch counters. The server owns no model logic; it turns JSON into a
`GenerateRequest`, hands it to the batcher, and awaits the future. That split is
deliberate: the engine can be benchmarked without HTTP, and the HTTP layer can be
tested without a trained model.

Run it with:

    python -m tinylm.serving.server --checkpoint runs/main/final.pt \
        --tokenizer data/tinystories/bpe2048.json --port 8000

    curl -s localhost:8000/generate -H 'content-type: application/json' \
        -d '{"prompt": "Once upon a time", "max_new_tokens": 32}'
"""

from __future__ import annotations

import argparse
import asyncio

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..bpe import DOCUMENT_SEPARATOR, load_tokenizer
from ..quantize import quantize_dynamic_int8
from .engine import DynamicBatcher, GenerateRequest, load_model


class GenerateBody(BaseModel):
    prompt: str | None = None
    prompt_ids: list[int] | None = None
    max_new_tokens: int = Field(default=32, ge=1, le=256)
    temperature: float = Field(default=1.0, ge=0.0, le=4.0)
    top_k: int | None = Field(default=None, ge=1)


def create_app(
    checkpoint: str,
    tokenizer_path: str,
    max_batch_size: int = 8,
    max_wait_ms: float = 10.0,
    int8: bool = False,
    device: str = "cpu",
) -> FastAPI:
    model = load_model(checkpoint, device=device)
    if int8:
        model = quantize_dynamic_int8(model)
    tokenizer = load_tokenizer(tokenizer_path)
    eot = tokenizer.token_to_id(DOCUMENT_SEPARATOR)
    engine = DynamicBatcher(
        model,
        tokenizer=tokenizer,
        max_batch_size=max_batch_size,
        max_wait_ms=max_wait_ms,
        device=device,
        eot_id=eot,
    ).start()

    app = FastAPI(title="tinylm serving", version="2.0")
    app.state.engine = engine
    app.state.tokenizer = tokenizer

    @app.get("/healthz")
    async def healthz():
        return {
            "ok": True,
            "n_params": model.n_params,
            "block_size": model.cfg.block_size,
            "vocab_size": model.cfg.vocab_size,
            "int8": int8,
        }

    @app.get("/stats")
    async def stats():
        return engine.summary()

    @app.post("/generate")
    async def generate(body: GenerateBody):
        if body.prompt is None and body.prompt_ids is None:
            raise HTTPException(status_code=400, detail="provide prompt or prompt_ids")
        if body.prompt_ids is not None:
            ids = list(body.prompt_ids)
        else:
            ids = tokenizer.encode(body.prompt, add_special_tokens=False).ids
        if not ids:
            raise HTTPException(status_code=400, detail="prompt is empty")
        request = GenerateRequest(
            prompt_ids=ids,
            max_new_tokens=body.max_new_tokens,
            temperature=body.temperature,
            top_k=body.top_k,
        )
        future = engine.submit(request)
        try:
            result = await asyncio.wrap_future(future)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "text": result.text,
            "tokens": result.token_ids,
            "finish_reason": result.finish_reason,
            "latency_ms": round(result.latency_ms, 2),
            "n_prompt_tokens": len(ids),
            "n_new_tokens": len(result.token_ids),
        }

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-batch-size", type=int, default=8)
    ap.add_argument("--max-wait-ms", type=float, default=10.0)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    app = create_app(
        args.checkpoint,
        args.tokenizer,
        max_batch_size=args.max_batch_size,
        max_wait_ms=args.max_wait_ms,
        int8=args.int8,
        device=args.device,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
