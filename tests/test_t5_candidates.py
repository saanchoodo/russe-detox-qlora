import json

import pytest
import torch
from transformers import BatchEncoding, T5Config, T5ForConditionalGeneration

import t5_candidates as pools
from common import sha256
from qwen import read_json


class Tokens:
    def __len__(self):
        return 12

    def __call__(self, texts, **kwargs):
        ids = torch.tensor([[int(text), 2] for text in texts])
        return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    def batch_decode(self, output, **kwargs):
        return [" ".join(map(str, row)) for row in output]


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(pools, "MAX_NEW", 4)
    torch.manual_seed(7)
    return T5ForConditionalGeneration(
        T5Config(
            vocab_size=16,
            n_positions=32,
            d_model=8,
            d_ff=16,
            d_kv=4,
            num_heads=2,
            num_layers=1,
            decoder_start_token_id=0,
            pad_token_id=0,
            eos_token_id=2,
        )
    ).eval()


def test_slot_schedule():
    p = pools.CandidateTemperatures(range(5), 3, "cpu")
    scores = torch.tensor([[0.5, 1, 0.1, 3.0]] * 10)
    outputs = p(None, scores)
    assert outputs[::5, 1].eq(0).all()
    assert outputs[:, 3].isneginf().all()
    assert outputs[::5, 0].isneginf().all()
    torch.testing.assert_close(outputs[1:5, 1], 1 / torch.tensor(pools.TEMPERATURES))
    assert outputs[:5].equal(outputs[5:])


def test_batches_and_resume(tmp_path, model):
    rows = [{"id": f"dev:{i}", "source": str(3 + i)} for i in range(4)]
    spec = {"samples": 5, "batch_size": 10, "seed": 42}

    def load():
        return model, Tokens()

    out = tmp_path / "T5.jsonl"
    pools.generate(rows, 2, tmp_path, spec, load)
    first = out.read_bytes()
    with out.open("ab") as stream:
        stream.write(b'{"id":')
    pools.generate(rows, 4, tmp_path, spec, load)
    assert out.read_bytes().startswith(first)
    records = [json.loads(x) for x in out.read_text().splitlines()]
    assert [r["id"] for r in records] == [r["id"] for r in rows]
    assert all(len(r["candidates"]) == 5 for r in records)
    assert sha256(out) == read_json(tmp_path / "T5.json")["sha256"]
    pools.generate(rows, 4, tmp_path / "repeat", spec, load)
    assert out.read_bytes() == (tmp_path / "repeat/T5.jsonl").read_bytes()
    pools.generate(rows, 4, tmp_path, spec, lambda: pytest.fail("unnecessary load"))
    with pytest.raises(ValueError, match="Настройки"):
        pools.generate(rows, 4, tmp_path, {**spec, "seed": 44}, load)
    out.write_bytes(out.read_bytes().replace(b"dev:0", b"dev:1"))
    with pytest.raises(ValueError, match="структура"):
        pools.generate(rows, 4, tmp_path, spec, load)


def test_more_slots_than_batch(model):
    answers = pools.draw(model, Tokens(), ["4"], samples=7, batch_size=3, seed=7)
    assert len(answers) == 1 and len(answers[0]) == 7
    assert all(0 <= int(token) < 12 for text in answers[0] for token in text.split())
