import argparse
import importlib.util
import json
from pathlib import Path

from kgqa.data.qa import QAExample, load_qa

ROOT = Path(__file__).resolve().parents[1]


def _load_translate_vi():
    spec = importlib.util.spec_from_file_location("translate_vi", ROOT / "scripts" / "translate_vi.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_translation_rules():
    tv = _load_translate_vi()
    assert tv.check_translation(
        "which movies starred December Boys actors",
        "Những bộ phim nào có sự tham gia của diễn viên trong December Boys?",
        "December Boys",
    ) == []
    assert "missing_topic_entity" in tv.check_translation(
        "who is a_b's father",
        "Ai là cha của a b?",
        "a_b",
    )
    assert "no_vietnamese_diacritics" in tv.check_translation(
        "who directed December Boys",
        "who directed December Boys?",
        "December Boys",
    )
    assert tv.check_translation("hi", "", "December Boys") == ["empty"]


def test_clean_reply_drops_labels_and_preambles():
    tv = _load_translate_vi()
    want = "Ai đạo diễn December Boys?"
    for raw in (want, f'"{want}"', f"Vietnamese question: {want}", f"Here is the translation:\n{want}",
                f"Sure, here it is.\n\n{want}", f"Bản dịch: {want}"):
        assert tv.clean_reply(raw) == want, raw
    assert tv.clean_reply("  ") == ""


def test_retry_tells_model_what_was_wrong_and_keeps_failed_rows(tmp_path, monkeypatch):
    tv = _load_translate_vi()
    examples = [QAExample("q1", "who is a_b's father", "a_b", ["c"], 1)]
    prompts_seen = []

    class FakeLLM:
        def generate(self, prompts):
            prompts_seen.extend(prompts)
            return ["Ai là cha của a b?"] * len(prompts)

    monkeypatch.setattr(tv, "build_planner", lambda cfg: FakeLLM())
    monkeypatch.setattr(tv, "sample_test_examples", lambda *a: examples)
    monkeypatch.setattr(tv, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(tv, "OUTPUT_DIR", tmp_path / "out")
    tv.main(argparse.Namespace(config="configs/planner/qwen2.5-7b-awq.yaml", prompt="prompts/translate_vi.txt",
                               datasets=["pq-mix"], sample=1, seed=42, max_retries=2, backend=None, tp=None))

    assert len(prompts_seen) == 3
    assert "missing_topic_entity" not in prompts_seen[0]
    assert "missing_topic_entity" in prompts_seen[1]
    log = json.loads((tmp_path / "out" / "translate_vi" / "pq-mix" / "log.jsonl").read_text(encoding="utf-8"))
    assert log["ok"] is False and log["attempts"] == 3
    assert load_qa(tmp_path / "data" / "processed" / "pq-mix-vi" / "test.jsonl")[0].question == "Ai là cha của a b?"


def test_tp_flag_reaches_config():
    src = (ROOT / "scripts" / "translate_vi.py").read_text(encoding="utf-8")
    assert '"--tp"' in src
