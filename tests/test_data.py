import csv

import pytest

from common import fetch, sha256
from prepare_data import align_baseline, check_sources, describe, parse_tsv


def test_quoted_and_multiline(tmp_path):
    path = tmp_path / "train.tsv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(
            ["index", "toxic_comment", "neutral_comment1", "neutral_comment2", "neutral_comment3"]
        )
        writer.writerow([77, 'Вопрос "да"\nили\t"нет"?', "Один", "Два", "Два"])
        writer.writerow([22, "Текст", "Ответ", "", ""])
    rows = parse_tsv(path, "train")
    assert rows[0] == {
        "id": "train:0",
        "source": 'Вопрос "да"\nили\t"нет"?',
        "references": ["Один", "Два", "Два"],
    }
    assert rows[1]["id"] == "train:1"
    assert describe(rows)["repeated_references_within_row"] == 1
    assert describe(rows)["rows_by_reference_count"] == {3: 1, 1: 1}


def test_test_split_needs_no_references(tmp_path):
    path = tmp_path / "test.tsv"
    path.write_text("toxic_comment\nТекст\n", encoding="utf-8")
    assert parse_tsv(path, "test") == [{"id": "test:0", "source": "Текст", "references": []}]


@pytest.mark.parametrize("record", ["\tОтвет\t\t", "Текст\t\tОтвет\t", "Текст\tОтвет"])
def test_missing_fields(tmp_path, record):
    path = tmp_path / "dev.tsv"
    path.write_text(
        "toxic_comment\tneutral_comment1\tneutral_comment2\tneutral_comment3\n" + record + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        parse_tsv(path, "dev")


@pytest.mark.parametrize("within", [True, False])
def test_prevent_duplicate_sources(within):
    a, b = {"source": "Текст"}, {"source": " текст "}
    with pytest.raises(ValueError):
        check_sources({"dev": [a, b]} if within else {"train": [a], "dev": [b]})


def test_empty_predictions_stay_in_place(tmp_path):
    path = tmp_path / "answers.txt"
    path.write_text(" A \n\nB\n", encoding="utf-8")
    rows = [{"id": f"dev:{i}"} for i in range(3)]
    result = align_baseline(path, rows)
    assert result[1] == {"id": "dev:1", "prediction": ""}
    assert [r["prediction"] for r in result] == ["A", "", "B"]
    with pytest.raises(ValueError):
        align_baseline(path, rows[:2])


def test_fetch_checks_integrity_and_preserves_local_data(tmp_path):
    src = tmp_path / "source"
    src.write_bytes(b"ok")
    target = tmp_path / "new" / "data"
    with pytest.raises(FileNotFoundError):
        fetch(src.as_uri(), target, sha256(src), offline=True)
    with pytest.raises(ValueError):
        fetch(src.as_uri(), target, "0" * 64, offline=False)
    assert not target.exists()
    fetch(src.as_uri(), target, sha256(src), offline=False)
    assert target.read_bytes() == b"ok"
    target.write_bytes(b"changed")
    with pytest.raises(ValueError):
        fetch(src.as_uri(), target, sha256(src), offline=False)
    assert target.read_bytes() == b"changed"
