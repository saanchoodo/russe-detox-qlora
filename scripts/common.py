"""Shared paths, checksums and verified downloads for RUSSE-2022."""

import hashlib
import json
import logging
import shutil
import tempfile
import time
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REVISION = "a2f79da9f0c11de5c6c0f55a62899db1eff426ff"
UPSTREAM = f"https://raw.githubusercontent.com/s-nlp/russe_detox_2022/{REVISION}"
RAW = ROOT / "data/raw"
PROCESSED = ROOT / "data/processed"
CACHE = ROOT / ".cache"
SIZES = {"train": 6948, "dev": 800, "test": 875}
BASELINES = {"B0": "delete", "B1": "t5_base_10000"}


def setup_logging(debug):
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest(name):
    lines = (ROOT / "docs" / name).read_text(encoding="utf-8").splitlines()
    return {path: digest for digest, path in (line.split() for line in lines)}


def verify(path, digest):
    if sha256(path) != digest:
        raise ValueError(f"SHA-256 не совпадает для {path}. Проверьте файл перед заменой.")
    logging.debug("SHA-256 OK %s", path)


def fetch(url, path, digest, offline):
    if path.exists():
        verify(path, digest)
        return
    if offline:
        raise FileNotFoundError(f"Нет локальной копии {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    logging.info("Загрузка %s", url)
    for attempt in range(3):
        try:
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                target = Path(tmp) / path.name
                with urlopen(url, timeout=90) as response, target.open("wb") as stream:
                    shutil.copyfileobj(response, stream, length=1024 * 1024)
                verify(target, digest)
                target.replace(path)
            return
        except OSError:
            if attempt == 2:
                raise
            logging.warning("Повтор загрузки %s", path.name)
            time.sleep(2**attempt)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
