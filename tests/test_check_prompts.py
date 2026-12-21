"""tools/check_prompts.py on the real docs/test_ai/prompts.csv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import check_prompts  # noqa: E402


def test_real_prompt_file_is_clean():
    assert check_prompts.check() == []


def test_bad_file_is_flagged(tmp_path):
    p = tmp_path / "p.csv"
    p.write_text("prompt_id,scenario,prompt\n1,free_fall,A magic ball.\n", encoding="utf-8")
    problems = check_prompts.check(p)
    assert any("expected 100 rows" in x for x in problems)
    assert any("forbidden word 'magic'" in x for x in problems)


def test_prompt_without_shadow_is_flagged(tmp_path):
    p = tmp_path / "p.csv"
    p.write_text("prompt_id,scenario,prompt\n1,free_fall,A ball falls. Static camera.\n", encoding="utf-8")
    assert any("missing 'shadow'" in x for x in check_prompts.check(p))
