import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import score_without_duplicates as swd

from kgqa.data.qa import QAExample, save_qa


def _ex(id, question, answer):
    return QAExample(id=id, question=question, topic_entity="t", answers=[answer], hops=2)


def test_scores_drop_only_questions_seen_in_train(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(swd, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(swd, "OUTPUT_DIR", tmp_path / "out")
    splits = tmp_path / "data" / "processed" / "toy"
    save_qa([_ex("tr", "seen", "x")], splits / "train.jsonl")
    save_qa([_ex("a", "seen", "x"), _ex("b", "new", "y")], splits / "test.jsonl")
    for seed, answer in enumerate(("y", "wrong")):
        folder = tmp_path / "out" / "agent" / "toy" / "m" / f"seed{seed}"
        folder.mkdir(parents=True)
        rows = [{"id": "a", "ranked": ["x"]}, {"id": "b", "ranked": [answer]}]
        (folder / "predictions_test_toy.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    swd.main(Namespace(dataset="toy", methods=None))
    out = capsys.readouterr().out
    assert "2 test questions, 1 also in train, 1 kept" in out
    assert "| m | 2 | 75.00 ± 35.36 | 50.00 ± 70.71 | 75.00 ± 35.36 | 50.00 ± 70.71 |" in out


def test_missing_predictions_stop_with_a_message(tmp_path, monkeypatch):
    monkeypatch.setattr(swd, "DATA_DIR", tmp_path)
    monkeypatch.setattr(swd, "OUTPUT_DIR", tmp_path)
    for split in ("train", "test"):
        save_qa([_ex("a", split, "x")], tmp_path / "processed" / "toy" / f"{split}.jsonl")
    with pytest.raises(SystemExit, match="no test predictions"):
        swd.main(Namespace(dataset="toy", methods=["m"]))
