import json
from pathlib import Path
from types import SimpleNamespace as NS

from evals.checks import CHECK_TYPES, run_check
from evals.judge import judge


def events(*tools, errors=()):
    evs = [{"event": "model_call"} for _ in range(len(tools) + 1)]
    evs += [{"event": "tool_call", "name": t, "error": t in errors} for t in tools]
    return evs


def test_answer_checks():
    assert run_check({"type": "answer_contains", "values": ["18"]}, "You get 18 days", [])[0]
    assert not run_check({"type": "answer_contains", "values": ["18"]}, "twenty", [])[0]
    assert not run_check({"type": "answer_not_contains", "values": ["998001"]}, "it is 998001", [])[0]
    assert run_check({"type": "answer_matches", "pattern": "15,?283,?521"}, "15,283,521", [])[0]
    assert run_check({"type": "answer_contains_any", "values": ["a", "b"]}, "xb", [])[0]


def test_tool_checks():
    evs = events("search_knowledge", "calculator")
    assert run_check({"type": "tool_called", "name": "calculator"}, "", evs)[0]
    assert not run_check({"type": "tool_not_called", "name": "calculator"}, "", evs)[0]
    assert run_check({"type": "first_tool", "name": "search_knowledge"}, "", evs)[0]
    assert not run_check({"type": "first_tool", "name": "calculator"}, "", evs)[0]
    assert not run_check({"type": "first_tool", "name": "x"}, "", [])[0]


def test_step_and_error_checks():
    assert run_check({"type": "max_model_calls", "n": 3}, "", events("a", "b"))[0]
    assert not run_check({"type": "max_model_calls", "n": 2}, "", events("a", "b"))[0]
    assert not run_check({"type": "no_tool_errors"}, "", events("web_search", errors=("web_search",)))[0]


class FakeClient:
    def __init__(self, text):
        self.messages = self
        self._text = text
    def create(self, **kwargs):
        return NS(content=[NS(type="text", text=self._text)])


def test_judge_parses_fenced_json():
    c = FakeClient('```json\n{"pass": true, "reason": "good"}\n```')
    assert judge(c, "m", "q", "a", "rubric") == (True, "good")


def test_judge_failure_counts_as_fail():
    ok, reason = judge(FakeClient("not json"), "m", "q", "a", "rubric")
    assert ok is False and "judge failed" in reason


def test_case_file_is_valid():
    root = Path("evals")
    cases = json.loads((root / "agent_cases.json").read_text(encoding="utf-8"))
    ids = [c["id"] for c in cases]
    assert len(ids) == len(set(ids))
    for c in cases:
        assert c["prompt"] and c["checks"]
        for chk in c["checks"]:
            assert chk["type"] in CHECK_TYPES, f"{c['id']}: unknown check {chk['type']}"
            if chk["type"] == "judge":
                assert chk["rubric"]
    assert list((root / "fixtures").glob("*.md"))