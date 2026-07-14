# Reproducibility

## Immutable inputs

| Item | Identity |
| --- | --- |
| Base encoder | `BAAI/bge-small-en-v1.5` |
| Base revision | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| S2ORC dataset revision | `8cfc394e83b2ebfcf38f90b508aea383df742439` |
| Training slice SHA-256 | `f618b8e4e6ae5f2cc0f176aa7e8fbfa57dd4c14410cd33106594bf02b10bb508` |
| Learned artifact SHA-256 | `3c8e7babb89cdf530c311935d143841513bceb7922b51534bcc9c5b5c6d80083` |
| Trainable values | 384, vocabulary row 3 only |

## Environment

```bash
python -m venv .venv
. .venv/bin/activate
pip install -e .
```

## Rebuild the training slice

```bash
python training/prepare_s2orc_slice.py --output training/s2orc_first4096.jsonl
shasum -a 256 training/s2orc_first4096.jsonl
```

The command must report the training-slice SHA in the table above. The slice is
selected from upstream train order with no benchmark query, qrel, or validation
selection.

## Re-run training

```bash
python training/train.py \
  --data training/s2orc_first4096.jsonl \
  --output reproduced_artifacts \
  --device mps
```

Use `--device cuda` or `--device cpu` when MPS is unavailable. Training asserts
that only row 3 receives a nonzero gradient, all non-separator rows and frozen
backbone state retain their hashes, and plain query outputs have zero drift.

## Verify the published artifact

```bash
shasum -a 256 artifacts/separator_row.pt artifacts/training_manifest.json
python - <<'PY'
import json
from pathlib import Path
import torch

artifact = Path("artifacts/separator_row.pt")
manifest = json.loads(Path("artifacts/training_manifest.json").read_text())
saved = torch.load(artifact, map_location="cpu", weights_only=True)
assert saved["separator_token"] == "[unused2]"
assert saved["separator_token_id"] == 3
assert tuple(saved["separator_row"].shape) == (384,)
assert manifest["effective_trainable_parameters"] == 384
print("artifact verified")
PY
```

The checked-in training manifest contains SHA-256 fingerprints for every
training citation and abstract. Evaluation adapters hard-fail exact benchmark
query or complete serialized-document overlap and report corpus-only text
exposure separately without modifying the benchmark.
