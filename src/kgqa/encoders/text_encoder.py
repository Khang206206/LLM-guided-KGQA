"""Sentence encoder for questions, sub-questions and relation names (replaces BERT in the paper).

Default is multilingual (intfloat/multilingual-e5-small) so the same agent can later take Vietnamese questions.
E5 models expect "query: " / "passage: " prefixes; they come from the config.
"""
from dataclasses import dataclass, field

import numpy as np
import torch

from ..data.qa import QAExample, question_template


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

    @torch.no_grad()
    def encode_tokens(self, texts: list[str], kind: str = "query", batch_size: int = 256,
                      max_length: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token vectors before pooling: (tokens [N, L, D] float32, mask [N, L] bool). Not cached, not normalised."""
        texts = [self.prefix[kind] + t for t in texts]
        tok, net = self.model[0].tokenizer, self.model[0].auto_model
        self.model.eval()
        outs, masks = [], []
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i : i + batch_size], padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt").to(net.device)
            outs.append(net(**enc).last_hidden_state.float().cpu())
            masks.append(enc["attention_mask"].bool().cpu())
        width = max(o.shape[1] for o in outs)
        pad = lambda t, v=0: torch.nn.functional.pad(t, (0, 0, 0, width - t.shape[1]) if t.dim() == 3 else (0, width - t.shape[1]))  # noqa: E731
        return torch.cat([pad(o) for o in outs]), torch.cat([pad(m) for m in masks])


@dataclass
class QuestionBank:
    """Frozen token vectors for every distinct question template (topic entity masked as <E>), computed once."""
    tokens: torch.Tensor            # [U, L, D] float16
    mask: torch.Tensor              # [U, L] bool
    template2idx: dict[str, int]
    topic_missing: float = field(default=0.0)  # share of questions that don't contain their topic entity verbatim

    @classmethod
    def build(cls, examples: list[QAExample], encoder, batch_size: int = 256, max_length: int = 64) -> "QuestionBank":
        template2idx: dict[str, int] = {}
        for e in examples:
            template2idx.setdefault(question_template(e), len(template2idx))
        tokens, mask = encoder.encode_tokens(list(template2idx), batch_size=batch_size, max_length=max_length)
        missing = sum(e.topic_entity not in e.question for e in examples) / max(1, len(examples))
        if missing:
            print(f"QuestionBank: {missing:.1%} of questions do not contain their topic entity verbatim")
        return cls(tokens.half(), mask, template2idx, missing)

    def index_examples(self, examples: list[QAExample]) -> list[int]:
        return [self.template2idx[question_template(e)] for e in examples]

    def to(self, device) -> "QuestionBank":
        self.tokens, self.mask = self.tokens.to(device), self.mask.to(device)
        return self

    def gather(self, q_indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.tokens[q_indices].float(), self.mask[q_indices]
