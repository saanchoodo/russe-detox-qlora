"""Generate all leaderboard fixtures from scratch, without predictions or model access."""

import hashlib
import json
from xml.etree import ElementTree

import numpy as np
import pytest

import leaderboard as lb
from common import SIZES, sha256, write_json, write_jsonl
from qwen import read_json


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.setitem(SIZES, "test", 24)
    test_hash = read_json(lb.FINAL)["test"]
    scores, files, measured = {}, {}, {}
    seed = np.random.default_rng(42)
    for name in (*lb.METHODS, *lb.PARTICIPANT):
        canonical = lb.ALIASES.get(name, name)
        digest = hashlib.sha256(canonical.encode()).hexdigest()
        if canonical not in scores:
            probs = seed.random(SIZES["test"]) ** (seed.uniform(0.2, 4))
            scores[canonical] = dict(STA=1.0, SIM=probs.mean(), FL=1.0, J=probs.mean())
            values = [
                dict(id=f"test:{i}", STA=1.0, SIM=p, FL=1.0, J=p) for i, p in enumerate(probs)
            ]
        else:
            values = measured[canonical]
        scores[name] = scores[canonical]
        measured[name] = values
        path = tmp_path / name / "scores.jsonl"
        write_jsonl(path, values)
        files[name] = dict(predictions_sha256=digest, scores_sha256=sha256(path))
        if name in lb.PARTICIPANT:
            base = tmp_path / "generation" / name
            write_jsonl(
                base / "human.jsonl",
                [
                    dict(id=f"test:{i}", STA=1, SIM=1, FL=i % 2, J=i % 2)
                    for i in range(SIZES["test"])
                ],
            )
            write_json(
                base / "generation.json",
                dict(
                    system=name,
                    participant=lb.PARTICIPANT[name],
                    split="test",
                    rows=SIZES["test"],
                    test_sha256=test_hash,
                    predictions_sha256=digest,
                    source_sha256=lb.NAMED_SHA,
                    human_sha256=sha256(base / "human.jsonl"),
                ),
            )
    write_json(
        tmp_path / "comparison.json",
        dict(
            split="test",
            rows=SIZES["test"],
            revision=lb.REVISION,
            test_sha256=test_hash,
            protocol_sha256=sha256(lb.FINAL),
            models=lb.pinned_models(),
            bootstrap=lb.BOOTSTRAP,
            systems=scores,
            files=files,
        ),
    )
    return tmp_path


def test_leaderboard(folder):
    result = lb.leaderboard(folder)
    systems = result["systems"]
    assert len(systems) == 21
    assert {s: systems[s]["archive_id"] for s in ("B1", "B0")} == {"B1": "R07", "B0": "R10"}
    assert "R07" not in systems and "R10" not in systems
    assert result["baseline_checks"]["R07 - B1"]["delta_J"] == 0.0
    assert sum(entry["human"] is not None for entry in systems.values()) == 13
    assert systems["B1"]["human"]["J"] == 0.5
    assert systems["S3"]["human"] is None
    assert list(systems) == sorted(systems, key=lambda n: -systems[n]["automatic"]["J"])
    assert len(result["contrasts"]) == 11
    for name in lb.CONTRASTS:
        delta = systems["S3"]["automatic"]["J"] - systems[name]["automatic"]["J"]
        compare = result["contrasts"][f"S3 - {name}"]
        assert compare["delta_J"] == pytest.approx(delta)
        assert compare["ci95"][0] < delta < compare["ci95"][1]
    text = list(ElementTree.fromstring(lb.render(result)).itertext())
    assert text.count("—") == 8
    assert "B1 / R07" in text and "S3 − Q16" in text


def test_score_each_baseline_only_once(folder):
    path = folder / "comparison.json"
    report = read_json(path)
    for duplicate in ("R07", "R10"):
        del report["systems"][duplicate]
        del report["files"][duplicate]
    write_json(path, report)
    systems = lb.leaderboard(folder)["systems"]
    assert len(systems) == 21
    assert systems["B0"]["human"]["J"] == systems["B1"]["human"]["J"] == 0.5


def test_record_drift_between_devices_without_double_counting(folder):
    report = read_json(folder / "comparison.json")
    path = folder / "R10" / "scores.jsonl"
    values = [json.loads(s) for s in path.read_text().splitlines()]
    for row in values:
        row["J"] += 1e-7
        row["SIM"] += 1e-7
    write_jsonl(path, values)
    report["files"]["R10"]["scores_sha256"] = sha256(path)
    for key in ("J", "SIM"):
        report["systems"]["R10"][key] += 1e-7
    write_json(folder / "comparison.json", report)
    result = lb.leaderboard(folder)
    assert "R10" not in result["systems"]
    assert result["baseline_checks"]["R10 - B0"]["delta_J"] == pytest.approx(1e-7)
    assert result["systems"]["B0"]["automatic"]["J"] == report["systems"]["B0"]["J"]


@pytest.mark.parametrize("error", ["prediction", "archive", "human", "scores"])
def test_mismatch_rejected(folder, error):
    if error in ("prediction", "archive"):
        path = folder / "comparison.json"
        report = read_json(path)
        key = "B0" if error == "prediction" else "R07"
        report["files"][key]["predictions_sha256"] = "0" * 64
        write_json(path, report)
    elif error == "human":
        (folder / "generation/R01/human.jsonl").write_text("wrong")
    else:
        (folder / "Q3/scores.jsonl").write_text("wrong")
    with pytest.raises(ValueError):
        lb.leaderboard(folder)
