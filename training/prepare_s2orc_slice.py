from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

from datasets import load_dataset


REVISION = "8cfc394e83b2ebfcf38f90b508aea383df742439"
PAIR_COUNT = 4_096
EXPECTED_SHA256 = "f618b8e4e6ae5f2cc0f176aa7e8fbfa57dd4c14410cd33106594bf02b10bb508"


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("training/s2orc_first4096.jsonl"))
    args = parser.parse_args()
    dataset = load_dataset(
        "sentence-transformers/s2orc",
        "abstract-citation-pair",
        split="train",
        streaming=True,
        revision=REVISION,
    )
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    scanned = 0
    empty = 0
    duplicates = 0
    iterator = iter(dataset)
    try:
        while len(rows) < PAIR_COUNT:
            raw = next(iterator)
            scanned += 1
            abstract = normalize(raw.get("abstract", ""))
            citation = normalize(raw.get("citation", ""))
            if not abstract or not citation:
                empty += 1
                continue
            pair_sha = hashlib.sha256((citation + "\0" + abstract).encode()).hexdigest()
            if pair_sha in seen:
                duplicates += 1
                continue
            seen.add(pair_sha)
            rows.append({"citation": citation, "abstract": abstract, "pair_sha256": pair_sha})
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
    payload = "".join(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n" for row in rows).encode()
    digest = hashlib.sha256(payload).hexdigest()
    if len(rows) != PAIR_COUNT or digest != EXPECTED_SHA256:
        raise RuntimeError(f"training slice mismatch: rows={len(rows)}, sha256={digest}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset": "sentence-transformers/s2orc",
        "configuration": "abstract-citation-pair",
        "revision": REVISION,
        "selection": "train_order_first_4096_unique_nonempty_normalized_pairs",
        "normalization": "strip_and_collapse_unicode_whitespace",
        "rows_scanned": scanned,
        "empty_rows_skipped": empty,
        "duplicate_pairs_skipped": duplicates,
        "pair_count": len(rows),
        "data_sha256": digest,
    }
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
