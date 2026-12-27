import pytest
from common import write_json, write_jsonl, sha256
from qwen import load_split
from quality import filter_rows, selected
from label_train import unique_pairs
import final

LIMITS = {"min_STA": 0.85, "min_J": 0.55}
ROWS = [
    {"id": "train:0", "source": "a", "references": ["a", "b", "b", "c"]},
    {"id": "train:1", "source": "z", "references": ["d", "e"]},
]


def scores():
    return [
        dict(id=p["id"], STA=sta, J=j)
        for p, (sta, j) in zip(
            unique_pairs(ROWS),
            [(1, 1), (0.85, 0.55), (0.8, 0.7), (1, 0.5), (0.75, 0.7)],
            strict=True,
        )
    ]


def test_filter_unique_and_limits():
    assert filter_rows(ROWS, scores(), LIMITS) == [dict(ROWS[0], references=["b"])]
    better = scores()
    better[2]["STA"] = 0.9
    assert filter_rows(ROWS, better, LIMITS)[0]["references"] == ["c"]
    with pytest.raises(ValueError):
        filter_rows(ROWS, better[:-1], LIMITS)
    with pytest.raises(ValueError):
        filter_rows(ROWS, reversed(better), LIMITS)


def test_wrong_label_hash(tmp_path):
    path = tmp_path / "quality.jsonl"
    write_jsonl(path, scores())
    write_json(tmp_path / "manifest.json", {"train": "hash", "rows": 5, "sha256": sha256(path)})
    assert len(selected(ROWS, "hash", LIMITS, tmp_path)[0]) == 1
    with pytest.raises(ValueError):
        selected(ROWS, "other", LIMITS, tmp_path)
    write_jsonl(path, [])
    with pytest.raises(ValueError):
        selected(ROWS, "hash", LIMITS, tmp_path)


def test_freeze(monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        load_split("test")
    monkeypatch.setattr(final, "verified_rows", lambda key: ([key], key))
    cfg = tmp_path / "config.json"
    cfg.write_text("{}")
    adapter = tmp_path / "epoch-1"
    adapter.mkdir()
    weights = adapter / "w"
    weights.write_bytes(b"weights")
    plan = dict(
        train="train",
        dev="dev",
        test="test",
        config=sha256(cfg),
        adapter=adapter.name,
        adapter_files={"w": sha256(weights)},
    )
    assert final.check_inputs(plan, cfg, tmp_path) == ((["test"], "test"), adapter)
    with pytest.raises(ValueError):
        final.check_inputs(dict(plan, test="unseen"), cfg, tmp_path)
    weights.write_bytes(b"replaced")
    with pytest.raises(ValueError):
        final.check_inputs(plan, cfg, tmp_path)


def test_reference_alignment_and_missing_meaning(tmp_path):
    from analyze_annotations import read_references

    path = tmp_path / "refs.jsonl"
    row = dict(id="test:4", reference="Спасибо", intent="Поблагодарить", type="иное")
    write_jsonl(path, [row])
    assert read_references(path, [4]) == [row]
    with pytest.raises(ValueError):
        read_references(path, [1])
    write_jsonl(path, [dict(row, intent=" ")])
    with pytest.raises(ValueError):
        read_references(path, [4])
