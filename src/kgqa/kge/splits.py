"""Triple splitting (90/5/5, seed 42) keeping inverse edges in the same split."""
import random

from kgqa.data.kg import INV_SUFFIX, KnowledgeGraph


def split_triples(
    raw_triples: list[tuple[str, str, str]],
    kg: KnowledgeGraph,
    seed: int = 42,
    ratios: tuple[float, float, float] = (0.90, 0.05, 0.05),
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Split raw triples 90/5/5 and expand each split with its _inv edges to prevent test leakage."""
    unique_raw = list(dict.fromkeys(raw_triples))
    rng = random.Random(seed)
    rng.shuffle(unique_raw)

    n = len(unique_raw)
    n_train = int(n * ratios[0])
    n_valid = int(n * ratios[1])

    raw_splits = (
        unique_raw[:n_train],
        unique_raw[n_train : n_train + n_valid],
        unique_raw[n_train + n_valid :],
    )

    def _expand_ids(triples: list[tuple[str, str, str]]) -> list[tuple[int, int, int]]:
        out: list[tuple[int, int, int]] = []
        seen: set[tuple[int, int, int]] = set()
        for h, r, t in triples:
            for a, rel, b in ((h, r, t), (t, r + INV_SUFFIX, h)):
                key = (kg.entity2id[a], kg.relation2id[rel], kg.entity2id[b])
                if key not in seen:
                    seen.add(key)
                    out.append(key)
        return out

    return _expand_ids(raw_splits[0]), _expand_ids(raw_splits[1]), _expand_ids(raw_splits[2])
