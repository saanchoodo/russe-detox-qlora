import pytest
from select_candidates import pool, choose, read_pool
from common import write_jsonl, sha256


def test_filters_and_shared_text():
    options = pool(
        "Не так!",
        ["Не так ...", "我", "Плохое решение"],
        ["Плохое решение", "Неудачно"],
        ["Я не могу помочь", "Спорно"],
    )
    assert list(options) == ["Плохое решение", "Неудачно", "Спорно"]
    result = choose("test:1", options, [0.7, 0.8, 0.9])
    assert result["Q16"]["prediction"] == "Неудачно"
    assert result["T32"]["prediction"] == "Плохое решение"
    assert result["S3"]["prediction"] == "Спорно"
    assert result["S3"]["unique_candidates"] == 3


def test_subpool_and_empty():
    options = pool("Пример", [""] * 32 + ["Иной"], [], [])
    r = choose("test:0", options, [0.2])
    assert r["T32"]["prediction"] == r["Q16"]["prediction"] == ""
    assert r["S3"]["prediction"] == "Иной"
    with pytest.raises(ValueError):
        choose("test:0", options, [])


def test_pool_alignment(tmp_path):
    p = tmp_path / "test.jsonl"
    write_jsonl(p, [{"id": "test:1", "candidates": ["a", "b"]}])
    for ids, n in [(["test:0"], 2), (["test:1"], 1)]:
        with pytest.raises(ValueError):
            read_pool(p, sha256(p), ids, n)


def test_expansion_keeps_incumbent_and_excludes_copies():
    from expand import extend, proofread

    assert proofread("зачем ,Ира", "Что?") == "Зачем, Ира?"
    assert proofread("В 9:15", "Позже.") == "В 9:15."
    known = pool("Совсем плохо", ["неудачно", "не нравится"], [], [])
    extra = extend("Совсем плохо", "неудачно", known, ["Совсем плохо!", "По-другому"])
    assert next(iter(extra)) == "неудачно"
    assert "Совсем плохо!" not in extra
    assert "Не нравится." in extra and "По-другому" in extra


def test_binary_agreement():
    from blind_summary import agreement

    assert agreement([0, 1], [0, 1]) == {"agreement": 1.0, "kappa": 1.0}
    assert agreement([0, 1], [1, 0]) == {"agreement": 0.0, "kappa": -1.0}
    assert agreement([0], [0])["kappa"] is None
    with pytest.raises(ValueError):
        agreement([1], [2])
