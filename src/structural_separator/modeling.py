from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def split_sentences(text: str) -> list[str]:
    chunks = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [chunk.strip() for chunk in chunks if chunk.strip()]


def build_shared_separator_document_ids(
    tokenizer: Any,
    raw: dict[str, str],
    *,
    separator_token_id: int,
    max_length: int,
) -> list[int]:
    if max_length < 3:
        raise ValueError("max_length must leave room for CLS, one separator, and SEP")
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("tokenizer must define CLS and SEP token ids")
    ids = [int(tokenizer.cls_token_id)]
    title = str(raw.get("title", "") or "").strip()
    if title:
        ids.append(int(separator_token_id))
        ids.extend(tokenizer.encode(title, add_special_tokens=False))
    for sentence in split_sentences(str(raw.get("text", "") or "")):
        ids.append(int(separator_token_id))
        ids.extend(tokenizer.encode(sentence, add_special_tokens=False))
    if len(ids) == 1:
        ids.append(int(separator_token_id))
    return ids[: max_length - 1] + [int(tokenizer.sep_token_id)]


def pad_token_sequences(sequences: list[list[int]], pad_token_id: int) -> tuple[Tensor, Tensor]:
    if not sequences or any(not sequence for sequence in sequences):
        raise ValueError("sequences must contain at least one nonempty row")
    maximum = max(len(sequence) for sequence in sequences)
    input_ids = torch.full((len(sequences), maximum), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), maximum), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        input_ids[row, : len(sequence)] = torch.tensor(sequence, dtype=torch.long)
        attention_mask[row, : len(sequence)] = 1
    return input_ids, attention_mask


class SharedStructuralSeparatorEncoder(nn.Module):
    def __init__(self, backbone: nn.Module, *, separator_token_id: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.separator_token_id = int(separator_token_id)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(False)
        embeddings = self.backbone.get_input_embeddings()
        if embeddings is None or not hasattr(embeddings, "weight"):
            raise ValueError("backbone must expose input word embeddings")
        self.word_embeddings = embeddings
        self.word_embeddings.weight.requires_grad_(True)
        self._gradient_hook = self.word_embeddings.weight.register_hook(self._restrict_gradient)

    @property
    def effective_trainable_parameters(self) -> int:
        return int(self.word_embeddings.weight.shape[1])

    def _restrict_gradient(self, gradient: Tensor) -> Tensor:
        selected = gradient[self.separator_token_id].clone()
        restricted = torch.zeros_like(gradient)
        restricted[self.separator_token_id] = selected
        return restricted

    def encode(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, return_dict=True)
        return F.normalize(outputs.last_hidden_state[:, 0], dim=1)

    def separator_row(self) -> Tensor:
        return self.word_embeddings.weight[self.separator_token_id].detach().clone()


@dataclass(frozen=True)
class BoundaryFieldLosses:
    total: Tensor
    retrieval: Tensor
    gram_conservation: Tensor


def _symmetric_contrastive(left: Tensor, right: Tensor, temperature: float) -> Tensor:
    logits = F.normalize(left, dim=1) @ F.normalize(right, dim=1).T / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))


def boundary_field_losses(
    query_vectors: Tensor,
    marked_document_vectors: Tensor,
    plain_document_vectors: Tensor,
    *,
    temperature: float,
) -> BoundaryFieldLosses:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if query_vectors.shape != marked_document_vectors.shape or query_vectors.shape != plain_document_vectors.shape:
        raise ValueError("query, marked document, and plain document vectors must have equal shapes")
    query_vectors = F.normalize(query_vectors, dim=1)
    marked_document_vectors = F.normalize(marked_document_vectors, dim=1)
    plain_document_vectors = F.normalize(plain_document_vectors, dim=1)
    retrieval = _symmetric_contrastive(query_vectors, marked_document_vectors, temperature)
    marked_gram = marked_document_vectors @ marked_document_vectors.T
    plain_gram = plain_document_vectors @ plain_document_vectors.T
    gram_conservation = torch.sqrt(torch.mean((marked_gram - plain_gram) ** 2) + 1e-12)
    return BoundaryFieldLosses(
        total=0.5 * (retrieval + gram_conservation),
        retrieval=retrieval,
        gram_conservation=gram_conservation,
    )
