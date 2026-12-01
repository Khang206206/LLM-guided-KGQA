"""In-memory KG with integer ids and adjacency lists (small KGs: MetaQA, PathQuestion)."""
from collections import defaultdict
from pathlib import Path

INV_SUFFIX = "_inv"


class KnowledgeGraph:
    def __init__(self, triples: list[tuple[str, str, str]], add_inverse: bool = True):
        self.entity2id: dict[str, int] = {}
        self.relation2id: dict[str, int] = {}
        self.adj: dict[int, list[tuple[int, int]]] = defaultdict(list)  # head -> [(rel, tail)]
        seen = set()
        for h, r, t in triples:
            edges = [(h, r, t)] + ([(t, r + INV_SUFFIX, h)] if add_inverse else [])
            for a, rel, b in edges:
                key = (self._eid(a), self._rid(rel), self._eid(b))
                if key not in seen:
                    seen.add(key)
                    self.adj[key[0]].append((key[1], key[2]))
        self.id2entity = {i: e for e, i in self.entity2id.items()}
        self.id2relation = {i: r for r, i in self.relation2id.items()}
        self.num_triples = len(seen)

    def _eid(self, e: str) -> int:
        return self.entity2id.setdefault(e, len(self.entity2id))

    def _rid(self, r: str) -> int:
        return self.relation2id.setdefault(r, len(self.relation2id))

    def neighbors(self, entity: int) -> list[tuple[int, int]]:
        return self.adj.get(entity, [])

    @property
    def relations(self) -> list[str]:
        return list(self.relation2id)

    @classmethod
    def from_tsv(cls, path: str | Path, add_inverse: bool = True) -> "KnowledgeGraph":
        return cls(read_triples(path), add_inverse=add_inverse)

    def __repr__(self) -> str:
        return f"KnowledgeGraph(entities={len(self.entity2id)}, relations={len(self.relation2id)}, triples={self.num_triples})"


def read_triples(path: str | Path) -> list[tuple[str, str, str]]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if len(parts) == 3:
            out.append((parts[0], parts[1], parts[2]))
    return out


def write_triples(triples, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(f"{h}\t{r}\t{t}\n" for h, r, t in triples), encoding="utf-8")


def relation_to_text(relation: str) -> str:
    """'__people__person__place_of_birth' -> 'people person place of birth'; 'starred_actors_inv' -> 'inverse of starred actors'."""
    inverse = relation.endswith(INV_SUFFIX)
    if inverse:
        relation = relation[: -len(INV_SUFFIX)]
    text = " ".join(relation.replace("__", " ").replace("_", " ").replace(".", " ").split())
    return f"inverse of {text}" if inverse else text
