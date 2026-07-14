from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from .modeling import (
    SharedStructuralSeparatorEncoder,
    build_shared_separator_document_ids,
    pad_token_sequences,
)


BASE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
BASE_MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
ARTIFACT_REVISION = "e8b0a9325409d791981b7410679ae8c152fd6e00"
ARTIFACT_SHA256 = "3c8e7babb89cdf530c311935d143841513bceb7922b51534bcc9c5b5c6d80083"
MANIFEST_SHA256 = "7c052cf792fa468fd2e9cf42a289dd906c8fa2f2619371428425c69d961da63b"
RAW_ROOT = f"https://raw.githubusercontent.com/thu-nmrc/bge-small-structural-separator/{ARTIFACT_REVISION}/artifacts"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _download_verified(url: str, destination: Path, expected_sha256: str) -> Path:
    if destination.exists() and _sha256(destination) == expected_sha256:
        return destination
    if not url.startswith("https://raw.githubusercontent.com/"):
        raise ValueError(f"Artifact URL must use the pinned GitHub HTTPS origin: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "structural-separator-retrieval"})
    with urllib.request.urlopen(request) as response:
        payload = response.read()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise RuntimeError(f"Downloaded artifact failed SHA256 verification: {url}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
        Path(temporary_name).replace(destination)
    except BaseException:
        Path(temporary_name).unlink(missing_ok=True)
        raise
    return destination


def _resolve_artifacts(artifact_dir: str | Path | None) -> tuple[Path, Path]:
    checkout_artifacts = Path(__file__).resolve().parents[2] / "artifacts"
    if artifact_dir is not None:
        directory = Path(artifact_dir).expanduser()
    elif checkout_artifacts.exists():
        directory = checkout_artifacts
    else:
        directory = Path.home() / ".cache/structural-separator-retrieval" / ARTIFACT_REVISION
        _download_verified(
            f"{RAW_ROOT}/separator_row.pt",
            directory / "separator_row.pt",
            ARTIFACT_SHA256,
        )
        _download_verified(
            f"{RAW_ROOT}/training_manifest.json",
            directory / "training_manifest.json",
            MANIFEST_SHA256,
        )
    artifact = directory / "separator_row.pt"
    manifest = directory / "training_manifest.json"
    if _sha256(artifact) != ARTIFACT_SHA256 or _sha256(manifest) != MANIFEST_SHA256:
        raise RuntimeError("Structural-separator artifacts failed immutable SHA256 verification")
    return artifact, manifest


class StructuralSeparatorEncoder:
    """Load the immutable H216 representation and encode queries or documents."""

    def __init__(
        self,
        *,
        artifact_dir: str | Path | None = None,
        base_model_source: str | Path | None = None,
        device: str | None = None,
        batch_size: int = 64,
    ) -> None:
        artifact_path, manifest_path = _resolve_artifacts(artifact_dir)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["artifact_sha256"] != ARTIFACT_SHA256:
            raise RuntimeError("Training manifest does not identify the pinned artifact")
        if manifest["encoder_revision"] != BASE_MODEL_REVISION:
            raise RuntimeError("Training manifest does not identify the pinned base revision")

        from transformers import AutoModel, AutoTokenizer

        source = str(base_model_source or BASE_MODEL_NAME)
        revision = None if base_model_source is not None else BASE_MODEL_REVISION
        self.device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.batch_size = int(batch_size)
        self.max_length = int(manifest["max_length"])
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
        backbone = AutoModel.from_pretrained(source, revision=revision).to(self.device)
        saved = torch.load(artifact_path, map_location="cpu", weights_only=True)
        separator_token_id = int(saved["separator_token_id"])
        if self.tokenizer.convert_ids_to_tokens(separator_token_id) != saved["separator_token"]:
            raise RuntimeError("Separator token does not match the pinned base tokenizer")
        with torch.no_grad():
            backbone.get_input_embeddings().weight[separator_token_id].copy_(saved["separator_row"])
        self.model = (
            SharedStructuralSeparatorEncoder(backbone, separator_token_id=separator_token_id).to(self.device).eval()
        )

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> np.ndarray:
        with torch.inference_mode():
            vectors = self.model.encode(input_ids.to(self.device), attention_mask.to(self.device))
        return vectors.cpu().numpy().astype(np.float32, copy=False)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        if not queries:
            return np.empty((0, 384), dtype=np.float32)
        outputs = []
        for start in range(0, len(queries), self.batch_size):
            tokens = self.tokenizer(
                list(queries[start : start + self.batch_size]),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            outputs.append(self._encode(tokens["input_ids"], tokens["attention_mask"]))
        return np.concatenate(outputs, axis=0)

    def encode_documents(self, documents: Sequence[dict[str, Any]]) -> np.ndarray:
        if not documents:
            return np.empty((0, 384), dtype=np.float32)
        sequences = [
            build_shared_separator_document_ids(
                self.tokenizer,
                {
                    "title": str(document.get("title", "") or ""),
                    "text": str(document.get("text", "") or ""),
                },
                separator_token_id=self.model.separator_token_id,
                max_length=self.max_length,
            )
            for document in documents
        ]
        outputs = []
        for start in range(0, len(sequences), self.batch_size):
            input_ids, attention_mask = pad_token_sequences(
                sequences[start : start + self.batch_size],
                int(self.tokenizer.pad_token_id),
            )
            outputs.append(self._encode(input_ids, attention_mask))
        return np.concatenate(outputs, axis=0)
