import importlib.util
from pathlib import Path

from kgqa.data.kg import write_triples
from kgqa.data.qa import QAExample, save_qa

ROOT = Path(__file__).resolve().parents[1]


def _load_data_stats():
    spec = importlib.util.spec_from_file_location("data_stats", ROOT / "scripts" / "data_stats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_compute_and_format_data_stats(tmp_path):
    ds = _load_data_stats()
    ds_dir = tmp_path / "toy-mix"
    save_qa(
        [
            QAExample("1", "who directed Movie A", "Movie A", ["Dir X"], 1, ["directed_by"]),
            QAExample("2", "who directed Movie B", "Movie B", ["Dir Y", "Dir Z"], 2, ["directed_by"]),
        ],
        ds_dir / "train.jsonl",
    )
    save_qa([QAExample("3", "who directed Movie C", "Movie C", ["Dir X"], 1)], ds_dir / "test.jsonl")
    write_triples([("Movie A", "directed_by", "Dir X"), ("Movie B", "directed_by", "Dir Y")], ds_dir / "kb.tsv")

    stats = ds.compute_dataset_stats(ds_dir)
    assert stats["train"] == 2 and stats["dev"] == 0 and stats["test"] == 1
    assert stats["entities"] == 4 and stats["relations"] == 1 and stats["triples"] == 2
    assert stats["hops"] == {1: 2, 2: 1}
    assert stats["ans_median"] == 1 and stats["ans_max"] == 2
    assert stats["templates"] == 1  # all collapse to "who directed <E>"

    md = ds.format_markdown([stats])
    tex = ds.format_latex([stats])
    assert "| toy-mix |" in md
    assert r"\begin{table}" in tex and "toy-mix" in tex
