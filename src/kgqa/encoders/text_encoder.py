"""Sentence encoder for questions, sub-questions and relation names (replaces BERT in the paper).

Default is multilingual (intfloat/multilingual-e5-small) so the same agent can later take Vietnamese questions.
E5 models expect "query: " / "passage: " prefixes; they come from the config.
"""
import numpy as np


class TextEncoder:
    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device: str | None = None,
                 query_prefix: str = "", passage_prefix: str = ""):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.prefix = {"query": query_prefix, "passage": passage_prefix}
        self._cache: dict[str, np.ndarray] = {}

    @classmethod
    def from_config(cls, cfg: dict, device: str | None = None) -> "TextEncoder":
        return cls(cfg["encoder"], device=device, query_prefix=cfg.get("encoder_query_prefix", ""),
                   passage_prefix=cfg.get("encoder_passage_prefix", ""))

    def encode(self, texts: list[str], kind: str = "query", batch_size: int = 256) -> np.ndarray:
        """L2-normalised embeddings, so dot product == cosine similarity. kind: "query" (questions,
        sub-questions) or "passage" (relation names). Results are cached."""
        texts = [self.prefix[kind] + t for t in texts]
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if missing:
            vecs = self.model.encode(missing, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
            self._cache.update(zip(missing, vecs))
        return np.stack([self._cache[t] for t in texts])
