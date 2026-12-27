"""Small synthetic fixtures only. No access to real held-out inputs or scores."""

import csv
import json
import sys

import pytest

import blind_summary
import compare_test as ct
import evaluate
from common import REVISION, SIZES, sha256, write_json, write_jsonl
from qwen import read_json


@pytest.fixture
def run(tmp_path, monkeypatch):
    folder = tmp_path / "test"
    data = tmp_path / "data"
    monkeypatch.setattr(evaluate, "PROCESSED", data)
    monkeypatch.setattr(ct, "PROCESSED", data)
    monkeypatch.setitem(SIZES, "test", 115)
    rows = [{"id": f"test:{i}", "source": f"=1+1, строка {i}\n!"} for i in range(115)]
    write_jsonl(data / "test.jsonl", rows)
    plan = {**read_json(ct.FINAL), "test": sha256(data / "test.jsonl")}
    monkeypatch.setattr(ct, "FINAL", tmp_path / "final.json")
    write_json(ct.FINAL, plan)
    write_json(folder / "config.json", {"plan": plan, "dtype": "torch.bfloat16"})
    for n, name in enumerate((*ct.REQUIRED, "Z")):
        path = (
            data / f"{name}_test.jsonl"
            if name in ct.BASELINES
            else folder / "generation" / name / f"{name}.jsonl"
        )
        write_jsonl(path, [{"id": r["id"], "prediction": f"Ответ {n}"} for r in rows])
        if name not in ct.BASELINES:
            config = {
                "config": read_json(ct.CONFIG) if name != "Z" else {"model": "extra"},
                "test": plan["test"],
                "train": plan["train"],
                "dtype": "torch.bfloat16",
            }
            if name == "S1":
                config["adapter"] = plan["adapter_files"]
            write_json(path.parent / "config.json", config)
            write_json(
                path.parent / "generation.json",
                {
                    "rows": len(rows),
                    "predictions_sha256": sha256(path),
                    "generation_seconds": 2,
                },
            )
        metrics = dict(STA=1.0, SIM=n / 8, FL=1.0, J=n / 8)
        write_jsonl(folder / name / "scores.jsonl", [{"id": r["id"], **metrics} for r in rows])
        write_json(
            folder / name / "summary.json",
            {
                "system": name,
                "split": "test",
                "rows": len(rows),
                "metrics": metrics,
                "models": ct.pinned_models(),
                "revision": REVISION,
                "predictions_sha256": sha256(path),
                "empty_predictions": 0,
                "elapsed_seconds": 1,
            },
        )
    write_json(
        data / "stats.json",
        {
            "revision": REVISION,
            "sha256": {p.name: sha256(p) for p in data.glob("*.jsonl")},
        },
    )
    return folder


def test_comparison_and_cli(run, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_test.py", "--run-dir", str(run), "--extra", "Z", "--blind-extra", "Z"],
    )
    ct.main()
    result = read_json(run / "comparison.json")
    assert result["rows"] == 115 and result["primary"] == "S1 - Q0"
    assert result["bootstrap"] == {"seed": 42, "repeats": 10_000}
    assert result["contrasts"]["S1 - Q0"] == {"delta_J": 0.25, "ci95": [0.25, 0.25]}
    assert result["contrasts"]["Z - S1"]["ci95"] == [0.125, 0.125]
    assert result["costs"]["Q0"]["generation_seconds"] == 2
    assert len(read_json(run / "blind/key.json")) == 400
    assert (run / "blind/ballot.csv").exists()
    assert not list((run / "blind").glob("ratings*"))


@pytest.mark.parametrize(
    "reason",
    ["scores", "rank", "pred", "source", "metrics", "models", "split", "gen", "adapter", "plan"],
)
def test_failed_audit(run, reason):
    base = run / "B0"
    if reason in ("scores", "rank"):
        path = base / "scores.jsonl"
        items = path.read_text().splitlines()
        if reason == "rank":
            items.reverse()
        else:
            items[0] = items[0].replace('"J": 0.0', '"J": 0.5')
        path.write_text("\n".join(items) + "\n")
    elif reason in ("pred", "source"):
        path = ct.PROCESSED / "test.jsonl" if reason == "source" else run / "generation/S1/S1.jsonl"
        path.write_text(path.read_text().replace("Ответ", "Подмена") + " ")
    elif reason == "gen":
        write_json(run / "generation/S1/generation.json", {"predictions_sha256": "wrong"})
    elif reason == "adapter":
        path = run / "generation/S1/config.json"
        write_json(path, {**read_json(path), "adapter": {"wrong": "adapter"}})
    elif reason == "plan":
        write_json(run / "config.json", {"plan": {}})
    else:
        path = base / "summary.json"
        summary = read_json(path)
        if reason == "metrics":
            summary[reason]["J"] = float("nan")
            path.write_text(json.dumps(summary))
        else:
            summary[reason] = {} if reason == "models" else "dev"
            write_json(path, summary)
    with pytest.raises(ValueError):
        ct.compare(run)


def fill(path, records):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=ct.COLUMNS)
        writer.writeheader()
        writer.writerows(records)


def test_paired_ballots_and_grading(run):
    _, rows, answers = ct.compare(run, ["Z"])
    ballot, key = ct.make_ballot(rows, answers)
    assert (ballot, key) == ct.make_ballot(rows, answers)
    assert len(ballot) == 300
    selected = {v["id"] for v in key.values()}
    assert len(selected) == 100
    assert {v["id"] for v in ct.make_ballot(rows, answers, ["Z"])[1].values()} == selected
    assert all(
        {v["system"] for v in key.values() if v["id"] == idx} == set(ct.BLIND) for idx in selected
    )
    assert len({v["system"] for k, v in key.items() if k.endswith("-1")}) == 3
    assert all(
        x["source"].startswith("«=") and set(x) == {"item", "source", "answer"}
        for x in ballot.values()
    )
    ct.save_ballot(run, ballot, key)
    with pytest.raises(ValueError, match="три оценки"):
        ct.aggregate([run / "ballot.csv"], ballot, key, "human")
    entries = [
        {**x, "neutral": int(key[item]["system"] == "S1"), "meaning": 1, "language": 1}
        for item, x in ballot.items()
    ]
    fill(run / "one.csv", reversed(entries))
    fill(run / "two.csv", [{**x, "meaning": 0} for x in entries])
    report = ct.aggregate([run / "one.csv", run / "two.csv"], ballot, key, "model")
    assert report["judge_kind"] == "model" and report["judges"] == 2
    ct.atomic_json(run / "ratings_model.json", report)
    blind_summary.run(run, [run / "one.csv", run / "two.csv"])
    votes = read_json(run / "votes.json")
    assert len(votes["items"]) == 300
    assert votes["agreement"]["meaning"]["kappa"] == 0
    assert votes["agreement"]["neutral"]["kappa"] == 1
    assert report["systems"]["S1"] == {
        "neutral": 1.0,
        "meaning": 0.5,
        "language": 1.0,
        "all_pass": 0.5,
    }
    assert report["systems"]["B1"]["all_pass"] == 0
    with pytest.raises(ValueError, match="несколько раз"):
        ct.aggregate([run / "one.csv"] * 2, ballot, key, "human")
    # Editing a copy is preferred. Even in-place ratings must survive a repeated command.
    fill(run / "ballot.csv", entries)
    before = sha256(run / "ballot.csv")
    ct.save_ballot(run, ballot, key)
    assert sha256(run / "ballot.csv") == before
    for bad in [
        entries[:-1],
        [*entries, entries[0]],
        [{**entries[0], "answer": "подмена"}, *entries[1:]],
        [{**entries[0], "language": 2}, *entries[1:]],
    ]:
        fill(run / "bad.csv", bad)
        with pytest.raises(ValueError):
            ct.aggregate([run / "bad.csv"], ballot, key, "human")
