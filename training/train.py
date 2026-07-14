from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer

from structural_separator import (
    SharedStructuralSeparatorEncoder,
    boundary_field_losses,
    build_shared_separator_document_ids,
    pad_token_sequences,
)


ENCODER = "BAAI/bge-small-en-v1.5"
ENCODER_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
EXPECTED_DATA_SHA256 = "f618b8e4e6ae5f2cc0f176aa7e8fbfa57dd4c14410cd33106594bf02b10bb508"
SEPARATOR_TOKEN = "[unused2]"
SEED = 216
BATCH_SIZE = 64
MICRO_BATCH_SIZE = 4
LEARNING_RATE = 0.01
TEMPERATURE = 0.05
MAX_LENGTH = 512


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def fingerprint(text: str) -> str:
    return hashlib.sha256(normalize(text).encode()).hexdigest()


def tensor_hash(hasher: Any, tensor: torch.Tensor) -> None:
    array = tensor.detach().cpu().contiguous().numpy()
    hasher.update(str(array.dtype).encode("ascii"))
    hasher.update(str(array.shape).encode("ascii"))
    hasher.update(array.tobytes())


def frozen_state_hash(model: torch.nn.Module, embedding_weight: torch.Tensor) -> str:
    hasher = hashlib.sha256()
    embedding_pointer = embedding_weight.data_ptr()
    for name, tensor in sorted(model.state_dict().items()):
        if tensor.data_ptr() == embedding_pointer:
            continue
        hasher.update(name.encode())
        tensor_hash(hasher, tensor)
    return hasher.hexdigest()


def non_separator_hash(weight: torch.Tensor, separator_id: int) -> str:
    hasher = hashlib.sha256()
    tensor_hash(hasher, weight[:separator_id])
    tensor_hash(hasher, weight[separator_id + 1 :])
    return hasher.hexdigest()


def encode_plain(backbone: torch.nn.Module, tokenizer: Any, texts: list[str], device: str) -> torch.Tensor:
    outputs = []
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            tokens = tokenizer(
                texts[start : start + BATCH_SIZE],
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            result = backbone(
                input_ids=tokens["input_ids"].to(device),
                attention_mask=tokens["attention_mask"].to(device),
                return_dict=True,
            )
            outputs.append(F.normalize(result.last_hidden_state[:, 0], dim=1).cpu())
    return torch.cat(outputs)


def encode_marked(
    field: SharedStructuralSeparatorEncoder,
    sequences: list[list[int]],
    pad_id: int,
    device: str,
) -> torch.Tensor:
    input_ids, attention_mask = pad_token_sequences(sequences, pad_id)
    return field.encode(input_ids.to(device), attention_mask.to(device))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("training/s2orc_first4096.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default=None)
    args = parser.parse_args()
    started = time.perf_counter()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    data_bytes = args.data.read_bytes()
    data_sha = hashlib.sha256(data_bytes).hexdigest()
    if data_sha != EXPECTED_DATA_SHA256:
        raise RuntimeError(f"training data SHA-256 mismatch: {data_sha}")
    rows = [json.loads(line) for line in data_bytes.decode().splitlines() if line.strip()]
    if len(rows) != 4_096:
        raise RuntimeError(f"expected 4096 training pairs, got {len(rows)}")
    citations = [row["citation"] for row in rows]
    abstracts = [row["abstract"] for row in rows]

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=ENCODER_REVISION)
    separator_id = int(tokenizer.convert_tokens_to_ids(SEPARATOR_TOKEN))
    if tokenizer.convert_ids_to_tokens(separator_id) != SEPARATOR_TOKEN:
        raise RuntimeError("separator token is not an exact base-vocabulary entry")
    backbone = AutoModel.from_pretrained(ENCODER, revision=ENCODER_REVISION).to(device).eval()
    query_vectors = encode_plain(backbone, tokenizer, citations, device)
    plain_document_vectors = encode_plain(backbone, tokenizer, abstracts, device)
    field = SharedStructuralSeparatorEncoder(backbone, separator_token_id=separator_id).to(device).eval()
    sequences = [
        build_shared_separator_document_ids(
            tokenizer,
            {"title": "", "text": abstract},
            separator_token_id=separator_id,
            max_length=MAX_LENGTH,
        )
        for abstract in abstracts
    ]

    frozen_before = frozen_state_hash(backbone, field.word_embeddings.weight)
    non_separator_before = non_separator_hash(field.word_embeddings.weight, separator_id)
    query_probe_before = encode_plain(backbone, tokenizer, citations[:64], device)
    optimizer = torch.optim.AdamW([field.word_embeddings.weight], lr=LEARNING_RATE, weight_decay=0.0)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(SEED)
    order = torch.randperm(len(rows), generator=generator).numpy()
    sums = {"total": 0.0, "retrieval": 0.0, "gram_conservation": 0.0}
    batches = 0
    fit_started = time.perf_counter()
    for start in range(0, len(order), BATCH_SIZE):
        indices = order[start : start + BATCH_SIZE]
        logical_sequences = [sequences[int(index)] for index in indices]
        cached = []
        with torch.no_grad():
            for micro_start in range(0, len(indices), MICRO_BATCH_SIZE):
                cached.append(
                    encode_marked(
                        field,
                        logical_sequences[micro_start : micro_start + MICRO_BATCH_SIZE],
                        tokenizer.pad_token_id,
                        device,
                    )
                )
        surrogate = torch.cat(cached).detach().requires_grad_(True)
        index_tensor = torch.from_numpy(indices)
        losses = boundary_field_losses(
            query_vectors[index_tensor].to(device),
            surrogate,
            plain_document_vectors[index_tensor].to(device),
            temperature=TEMPERATURE,
        )
        losses.total.backward()
        surrogate_gradient = surrogate.grad.detach()
        optimizer.zero_grad(set_to_none=True)
        for micro_start in range(0, len(indices), MICRO_BATCH_SIZE):
            micro_vectors = encode_marked(
                field,
                logical_sequences[micro_start : micro_start + MICRO_BATCH_SIZE],
                tokenizer.pad_token_id,
                device,
            )
            micro_vectors.backward(surrogate_gradient[micro_start : micro_start + len(micro_vectors)])
        nonzero_rows = torch.where(torch.any(field.word_embeddings.weight.grad != 0, dim=1))[0].cpu().tolist()
        if nonzero_rows != [separator_id]:
            raise RuntimeError(f"gradient escaped separator row: {nonzero_rows}")
        optimizer.step()
        for name in sums:
            sums[name] += float(getattr(losses, name).detach().cpu())
        batches += 1
        print(json.dumps({"batch": batches, **{name: sums[name] / batches for name in sums}}), flush=True)

    fit_seconds = time.perf_counter() - fit_started
    frozen_after = frozen_state_hash(backbone, field.word_embeddings.weight)
    non_separator_after = non_separator_hash(field.word_embeddings.weight, separator_id)
    query_probe_after = encode_plain(backbone, tokenizer, citations[:64], device)
    query_drift = float(torch.max(torch.abs(query_probe_before - query_probe_after)))
    if frozen_before != frozen_after or non_separator_before != non_separator_after or query_drift != 0:
        raise RuntimeError("training changed frozen parameters or query outputs")

    args.output.mkdir(parents=True, exist_ok=True)
    artifact_path = args.output / "separator_row.pt"
    torch.save(
        {
            "separator_token": SEPARATOR_TOKEN,
            "separator_token_id": separator_id,
            "separator_row": field.separator_row().cpu(),
        },
        artifact_path,
    )
    manifest = {
        "candidate": "Shared Structural Separator Field Encoder",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "encoder": ENCODER,
        "encoder_revision": ENCODER_REVISION,
        "embedding_dimension": int(query_vectors.shape[1]),
        "pooling": "normalized_CLS",
        "max_length": MAX_LENGTH,
        "separator_token": SEPARATOR_TOKEN,
        "separator_token_id": separator_id,
        "effective_trainable_parameters": field.effective_trainable_parameters,
        "seed": SEED,
        "epochs": 1,
        "logical_batch_size": BATCH_SIZE,
        "exact_gradient_cache_micro_batch_size": MICRO_BATCH_SIZE,
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": 0.0,
        "temperature": TEMPERATURE,
        "loss": "equal_mean_symmetric_citation_InfoNCE_and_RMS_document_Gram_conservation",
        "negative_mining": False,
        "validation_selection": False,
        "training_data_sha256": data_sha,
        "training_pairs": len(rows),
        "dataset_revision": "8cfc394e83b2ebfcf38f90b508aea383df742439",
        "device": device,
        "batches": batches,
        "mean_training_losses": {name: value / batches for name, value in sums.items()},
        "fit_seconds": fit_seconds,
        "elapsed_seconds": time.perf_counter() - started,
        "frozen_state_sha256_before": frozen_before,
        "frozen_state_sha256_after": frozen_after,
        "non_separator_embedding_sha256_before": non_separator_before,
        "non_separator_embedding_sha256_after": non_separator_after,
        "plain_query_max_abs_drift": query_drift,
        "artifact_sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
        "training_query_sha256": [fingerprint(text) for text in citations],
        "training_document_sha256": [fingerprint(text) for text in abstracts],
    }
    (args.output / "training_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if not key.startswith("training_")}, indent=2))


if __name__ == "__main__":
    main()
