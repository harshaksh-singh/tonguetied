"""The committed held-out files and the manifest are exactly what the generator writes."""

import json
from pathlib import Path

from tonguetied.data.generate import by_split, dataset_digest, to_jsonl

DATA = Path(__file__).resolve().parents[1] / "data"


def test_committed_files_match_the_generator() -> None:
    splits = by_split()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    assert "f4b9fad5-6a55-4827-9022-42edbc2370d9" in manifest["canary"]
    for name, examples in splits.items():
        assert manifest[name]["sha256"] == dataset_digest(examples), f"run `uv run tonguetied data` ({name})"
    for name in ("dev", "test"):
        assert (DATA / f"{name}.jsonl").read_text(encoding="utf-8") == to_jsonl(splits[name]), name
