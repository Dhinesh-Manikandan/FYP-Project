"""Text embedding adapters used by dense retrieval."""

from __future__ import annotations

from importlib import import_module
from typing import Sequence

import numpy as np


class SentenceTransformerEmbedder:
    """Encode text with a locally cached or downloaded SentenceTransformer."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        try:
            sentence_transformers = import_module("sentence_transformers")
        except ModuleNotFoundError as exc:
            if exc.name != "sentence_transformers":
                raise
            raise RuntimeError(
                "Install the embeddings extra with "
                "`py -m pip install -e \".[embeddings]\"` to use embeddings."
            ) from exc

        self.model_name = model_name
        self._model = sentence_transformers.SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return a finite float32 matrix, one embedding per input string."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)
