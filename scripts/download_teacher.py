"""Fetch the pinned external ruT5 weights with SHA-256 verification."""

from common import ROOT, fetch, setup_logging
from t5_candidates import MODEL, REVISION, HASHES

if __name__ == "__main__":
    setup_logging(False)
    for name, digest in HASHES.items():
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
        fetch(url, ROOT / ".cache/teacher" / name, digest, offline=False)
