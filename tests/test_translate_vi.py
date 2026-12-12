import importlib.util
from pathlib import Path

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
