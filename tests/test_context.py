from src.harness.context import Conversation, trim_tool_results, with_cache_breakpoint


def results_msg(*contents):
    return {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": f"t{i}", "content": c}
        for i, c in enumerate(contents)]}


def test_start_messages_alternate_and_include_history():
    c = Conversation()
    c.record("q1", "a1")
    msgs = c.start_messages("q2")
    assert [m["role"] for m in msgs] == ["user", "assistant", "user"]
    assert msgs[-1]["content"] == "q2"


def test_compaction_summarizes_oldest_turns():
    seen = []
    def summarizer(old, dropped):
        seen.append([t["question"] for t in dropped])
        return "summary!"
    c = Conversation(max_chars=100, keep_last=1, summarizer=summarizer)
    c.record("q1", "x" * 80)
    c.record("q2", "y" * 80)
    assert seen == [["q1"]] and c.summary == "summary!"
    assert [t["question"] for t in c.turns] == ["q2"]
    assert c.start_messages("q3")[0]["content"].startswith("Background notes")


def test_summarizer_failure_does_not_break():
    def boom(old, dropped):
        raise RuntimeError("api down")
    c = Conversation(max_chars=10, keep_last=1, summarizer=boom)
    c.record("q1", "x" * 50)
    c.record("q2", "y" * 50)
    assert len(c.turns) == 1


def test_no_summarizer_just_drops_oldest():
    c = Conversation(max_chars=10, keep_last=1)
    c.record("q1", "x" * 50)
    c.record("q2", "y" * 50)
    assert [t["question"] for t in c.turns] == ["q2"] and c.summary == ""


def test_trim_noop_under_budget():
    msgs = [results_msg("a" * 100)]
    assert trim_tool_results(msgs, max_chars=1000)[0] == 0
    assert msgs[0]["content"][0]["content"] == "a" * 100


def test_trim_keeps_recent_results_and_ids():
    msgs = [results_msg(ch * 5000) for ch in "abcd"]
    trimmed, before, after = trim_tool_results(msgs, max_chars=10000, keep_last=2)
    blocks = [m["content"][0] for m in msgs]
    assert trimmed == 2 and after < before
    assert "trimmed" in blocks[0]["content"] and "trimmed" in blocks[1]["content"]
    assert blocks[2]["content"] == "c" * 5000 and blocks[3]["content"] == "d" * 5000
    assert blocks[0]["tool_use_id"] == "t0"
    assert trim_tool_results(msgs, max_chars=10000, keep_last=2)[0] == 0   # stable


def test_trim_drops_thinking_blocks_bound_to_changed_history():
    thinking = {"type": "thinking", "thinking": "private reasoning", "signature": "signed"}
    text = {"type": "text", "text": "visible"}
    msgs = [
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                      "content": "x" * 5000}]},
        {"role": "assistant", "content": [thinking, text]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t2",
                                      "content": "y" * 5000}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t3",
                                           "name": "calculator",
                                           "input": {"expression": "2+2"}}]},
    ]

    trimmed, _, _ = trim_tool_results(msgs, max_chars=5000, keep_last=1)

    assert trimmed == 1
    assert msgs[1]["content"] == [text]
    assert msgs[3]["content"][0]["type"] == "tool_use"


def test_breakpoint_on_string_message_does_not_mutate():
    msgs = [{"role": "user", "content": "hello"}]
    out = with_cache_breakpoint(msgs)
    assert out[-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert msgs[0]["content"] == "hello"


def test_breakpoint_on_tool_results_only_last_block():
    msgs = [results_msg("x", "y")]
    out = with_cache_breakpoint(msgs)
    assert "cache_control" in out[-1]["content"][-1]
    assert "cache_control" not in out[-1]["content"][0]
    assert "cache_control" not in msgs[0]["content"][-1]