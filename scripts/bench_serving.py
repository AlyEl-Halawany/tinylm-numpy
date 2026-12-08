"""Measure the serving path: cache, batching, quantization, and HTTP.

Four measurements, each written to results/serving.json with the hardware it ran
on:

1. Cache. Tokens per second at batch 1 with and without the key/value cache, at
   a fixed context length. The no-cache path recomputes the whole context for
   every new token, which is the honest baseline.
2. Batching. Throughput and per-request latency for groups of 1, 2, 4 and 8
   concurrent requests through the engine.
3. Quantization. Single-request latency for the float32 and int8 models, plus
   the held-out loss of each, because a speedup that costs accuracy is not a
   speedup.
4. HTTP. Latency percentiles and throughput against the running server at
   several concurrency levels. The client shares the single core with the
   server, so these numbers include client overhead and are a lower bound.

    python scripts/bench_serving.py --checkpoint runs/main/final.pt \
        --tokenizer data/tinystories/bpe2048.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import torch

from tinylm.bpe import load_tokenizer
from tinylm.corpus import load_streams
from tinylm.evaluate import held_out_loss
from tinylm.quantize import quantize_dynamic_int8
from tinylm.serving.engine import DynamicBatcher, GenerateRequest, load_model
from tinylm.trainer import fixed_eval_batches


def bench_cache(model, prompt_len: int = 64, new_tokens: int = 64, repeats: int = 3) -> dict:
    torch.manual_seed(0)
    prompt = torch.randint(0, model.cfg.vocab_size, (1, prompt_len))
    out = {}
    for use_cache in (True, False):
        model.generate(prompt, 4, temperature=0.0, use_cache=use_cache)  # warm up
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            model.generate(prompt, new_tokens, temperature=0.0, use_cache=use_cache)
            times.append(time.perf_counter() - start)
        best = min(times)
        out["with_cache" if use_cache else "no_cache"] = {
            "seconds": round(best, 3),
            "tokens_per_sec": round(new_tokens / best, 1),
            "prompt_tokens": prompt_len,
            "new_tokens": new_tokens,
        }
    out["speedup"] = round(
        out["with_cache"]["tokens_per_sec"] / out["no_cache"]["tokens_per_sec"], 2
    )
    return out


def bench_batching(model, tokenizer, prompt_len: int = 32, new_tokens: int = 32, repeats: int = 3) -> dict:
    _, valid_ids, _ = load_streams("data/tinystories")
    starts = [1000 * i for i in range(8)]
    prompts = [valid_ids[s : s + prompt_len].tolist() for s in starts]
    rows = []
    for batch_size in (1, 2, 4, 8):
        engine = DynamicBatcher(
            model, tokenizer=tokenizer, max_batch_size=batch_size, max_wait_ms=25.0, seed=0
        ).start()
        latencies, walls = [], []
        for _ in range(repeats):
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=batch_size) as pool:
                futures = [
                    pool.submit(
                        engine.generate,
                        GenerateRequest(prompt_ids=prompts[i % len(prompts)], max_new_tokens=new_tokens, temperature=0.7),
                    )
                    for i in range(batch_size)
                ]
                results = [f.result() for f in futures]
            walls.append(time.perf_counter() - start)
            latencies.extend(r.latency_ms for r in results)
        engine.stop()
        rows.append(
            {
                "concurrency": batch_size,
                "requests": batch_size * repeats,
                "mean_batch_size": round(engine.summary()["mean_batch_size"], 2),
                "p50_latency_ms": round(statistics.median(latencies), 1),
                "p95_latency_ms": round(sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)], 1),
                "throughput_req_per_sec": round(batch_size / statistics.mean(walls), 2),
                "throughput_tokens_per_sec": round(batch_size * new_tokens / statistics.mean(walls), 1),
            }
        )
    return {"new_tokens": new_tokens, "prompt_tokens": prompt_len, "rows": rows}


def bench_int8(model, tokenizer, new_tokens: int = 32, repeats: int = 5) -> dict:
    _, valid_ids, _ = load_streams("data/tinystories")
    prompt = valid_ids[:32].tolist()
    batches = fixed_eval_batches(valid_ids, 8, model.cfg.block_size, 8, "cpu")
    out = {}
    for name, candidate in (("float32", model), ("int8", quantize_dynamic_int8(model))):
        engine = DynamicBatcher(candidate, tokenizer=tokenizer, max_batch_size=1, max_wait_ms=0.0, seed=0).start()
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            engine.generate(GenerateRequest(prompt_ids=prompt, max_new_tokens=new_tokens, temperature=0.0))
            times.append((time.perf_counter() - start) * 1000.0)
        engine.stop()
        loss = held_out_loss(candidate, batches)
        out[name] = {
            "p50_latency_ms": round(statistics.median(times), 1),
            "tokens_per_sec": round(new_tokens / (statistics.median(times) / 1000.0), 1),
            "val_loss": round(loss["loss"], 4),
            "perplexity": round(loss["perplexity"], 3),
            "bytes_on_disk": None,
        }
        if name == "int8":
            path = Path("runs/main/int8.pt")
            from tinylm.quantize import save

            out[name]["bytes_on_disk"] = save(candidate, path)
    out["float32"]["bytes_on_disk"] = Path("runs/main/final.pt").stat().st_size
    out["latency_speedup"] = round(
        out["float32"]["p50_latency_ms"] / out["int8"]["p50_latency_ms"], 2
    )
    out["val_loss_delta"] = round(out["int8"]["val_loss"] - out["float32"]["val_loss"], 4)
    return out


def bench_http(checkpoint: str, tokenizer_path: str, concurrency=(1, 4, 8, 16), per_level: int = 24) -> dict:
    port = 8123
    cmd = [
        sys.executable,
        "-m",
        "tinylm.serving.server",
        "--checkpoint",
        checkpoint,
        "--tokenizer",
        tokenizer_path,
        "--port",
        str(port),
        "--max-batch-size",
        "8",
        "--max-wait-ms",
        "10",
    ]
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        client = httpx.Client(timeout=60.0)
        for _ in range(120):
            try:
                if client.get(f"http://127.0.0.1:{port}/healthz").status_code == 200:
                    break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("server did not become healthy")
        _, valid_ids, _ = load_streams("data/tinystories")
        prompts = [valid_ids[500 * i : 500 * i + 24].tolist() for i in range(8)]
        rows = []
        for level in concurrency:
            def one(i: int):
                start = time.perf_counter()
                r = client.post(
                    f"http://127.0.0.1:{port}/generate",
                    json={"prompt_ids": prompts[i % len(prompts)], "max_new_tokens": 32, "temperature": 0.7},
                )
                r.raise_for_status()
                return (time.perf_counter() - start) * 1000.0

            one(0)  # warm up
            start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=level) as pool:
                latencies = list(pool.map(one, range(per_level)))
            wall = time.perf_counter() - start
            rows.append(
                {
                    "concurrency": level,
                    "requests": per_level,
                    "p50_latency_ms": round(statistics.median(latencies), 1),
                    "p95_latency_ms": round(sorted(latencies)[max(0, int(0.95 * len(latencies)) - 1)], 1),
                    "throughput_req_per_sec": round(per_level / wall, 2),
                    "throughput_tokens_per_sec": round(per_level * 32 / wall, 1),
                }
            )
        stats = client.get(f"http://127.0.0.1:{port}/stats").json()
        client.close()
        return {"port": port, "new_tokens": 32, "rows": rows, "server_stats": stats}
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="runs/main/final.pt")
    ap.add_argument("--tokenizer", default="data/tinystories/bpe2048.json")
    ap.add_argument("--out", default="results/serving.json")
    ap.add_argument("--skip-http", action="store_true")
    args = ap.parse_args()

    tokenizer = load_tokenizer(args.tokenizer)
    model = load_model(args.checkpoint).eval()
    result = {
        "checkpoint": args.checkpoint,
        "n_params": model.n_params,
        "hardware": {
            "device": "cpu",
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
        },
        "cache": bench_cache(model),
        "batching": bench_batching(model, tokenizer),
        "quantization": bench_int8(model, tokenizer),
    }
    if not args.skip_http:
        result["http"] = bench_http(args.checkpoint, args.tokenizer)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "http"}, indent=2))
    if "http" in result:
        print(json.dumps(result["http"], indent=2))


if __name__ == "__main__":
    main()
