"""The HTTP layer answers, validates and batches, without a trained model."""

import pytest

torch = pytest.importorskip("torch")
fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from tinylm.bpe import DOCUMENT_SEPARATOR, train_bpe
from tinylm.serving.server import create_app
from tinylm.torch_model import GPT, GPTConfig


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=300, block_size=48, n_layer=2, n_head=2, d_model=32)
    model = GPT(cfg).eval()
    ckpt = tmp_path_factory.mktemp("serve") / "ckpt.pt"
    torch.save({"model": model.state_dict(), "model_cfg": cfg.to_dict()}, ckpt)
    text = tmp_path_factory.mktemp("serve") / "text.txt"
    text.write_text(("Once upon a time there was a cat.\n" + DOCUMENT_SEPARATOR + "\n") * 30)
    tok_path = tmp_path_factory.mktemp("serve") / "bpe.json"
    train_bpe([text], vocab_size=300, out_path=tok_path)
    app = create_app(str(ckpt), str(tok_path), max_batch_size=4, max_wait_ms=5.0)
    with TestClient(app) as c:
        yield c


def test_healthz(client):
    body = client.get("/healthz").json()
    assert body["ok"] is True
    assert body["vocab_size"] == 300


def test_generate_returns_tokens_and_text(client):
    body = client.post("/generate", json={"prompt": "Once upon a time", "max_new_tokens": 8}).json()
    assert len(body["tokens"]) == 8
    assert isinstance(body["text"], str)
    assert body["finish_reason"] in {"length", "endoftext"}


def test_generate_rejects_empty_prompt(client):
    response = client.post("/generate", json={"prompt": "", "max_new_tokens": 4})
    assert response.status_code == 400


def test_generate_rejects_missing_prompt(client):
    response = client.post("/generate", json={"max_new_tokens": 4})
    assert response.status_code == 400


def test_generate_rejects_oversized_request(client):
    response = client.post("/generate", json={"prompt_ids": [1] * 40, "max_new_tokens": 32})
    assert response.status_code == 400


def test_stats_endpoint(client):
    client.post("/generate", json={"prompt": "Once", "max_new_tokens": 4})
    stats = client.get("/stats").json()
    assert stats["requests"] >= 1
    assert stats["max_batch_size"] == 4
