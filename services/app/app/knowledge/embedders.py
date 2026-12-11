from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

_WORD = re.compile(r"\w+", re.U)


class Embedder(Protocol):
    id: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class HashEmbedder:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.id = f"hash-v1-{dim}"

    def _features(self, text: str):
        for w in _WORD.findall(text.lower()):
            yield "w:" + w, 1.0
            padded = f"^{w}$"
            for i in range(len(padded) - 2):
                yield "c:" + padded[i:i + 3], 0.5

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for feat, weight in self._features(text):
            h = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            n = int.from_bytes(h, "big")
            v[n % self.dim] += weight if (n >> 63) & 1 else -weight
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FastEmbedEmbedder:
    def __init__(self, model: str, dim: int):
        from fastembed import TextEmbedding

        supported = {m["model"]: m["dim"] for m in TextEmbedding.list_supported_models()}
        if model not in supported:
            raise ValueError(f"fastembed не знает модель {model!r}. Доступные: {sorted(supported)}")
        if supported[model] != dim:
            raise ValueError(f"У модели {model} размерность {supported[model]}, а в конфиге dim={dim}")
        self._model = TextEmbedding(model_name=model)
        self.dim = dim
        self.id = f"fastembed:{model}"
        self._e5 = "e5" in model.lower()

    def embed_documents(self, texts):
        texts = [("passage: " + t) if self._e5 else t for t in texts]
        return [list(map(float, v)) for v in self._model.embed(texts)]

    def embed_query(self, text):
        text = ("query: " + text) if self._e5 else text
        return [float(x) for x in next(iter(self._model.embed([text])))]


def make_embedder(backend: str, model: str, dim: int) -> Embedder:
    if backend == "hash":
        return HashEmbedder(dim)
    if backend == "fastembed":
        return FastEmbedEmbedder(model, dim)
    raise ValueError(f"неизвестный embedder backend: {backend!r}")
