from types import SimpleNamespace as NS
from src.harness.tracing import Tracer, read_trace, format_trace, preview

def fake_resp(i=100, o=20, stop="tool_use"):
    return NS(stop_reason=stop, usage=NS(input_tokens=i, output_tokens=o,
              cache_read_input_tokens=0, cache_creation_input_tokens=None))

def test_tracer_records_events_and_totals(tmp_path):
    t = Tracer("m", directory=tmp_path)
    t.log("run_start", model="m", question="q", max_steps=5)
    t.model_call(1, fake_resp(100, 20), 0.5)
    t.tool_call(1, "calculator", {"expression": "2+2"}, "4", 0.01)
    t.end("ok", "done")
    events = read_trace(t.path)
    assert [e["event"] for e in events] == ["run_start", "model_call", "tool_call", "run_end"]
    assert events[-1]["totals"]["input_tokens"] == 100
    assert events[-1]["totals"]["tool_calls"] == 1

def test_tool_error_is_flagged(tmp_path):
    t = Tracer("m", directory=tmp_path)
    t.tool_call(1, "web_search", {}, "Error: timeout", 0.2)
    assert read_trace(t.path)[0]["error"] is True

def test_format_trace_shows_steps_and_totals(tmp_path):
    t = Tracer("m", directory=tmp_path)
    t.log("run_start", model="m", question="what is 2+2?", max_steps=5)
    t.model_call(1, fake_resp(), 0.5)
    t.tool_call(1, "calculator", {"expression": "2+2"}, "4", 0.01)
    t.end("ok", "4")
    text = format_trace(t.path)
    assert "step 1" in text and "calculator" in text and "Status: ok" in text

def test_unfinished_trace_is_marked(tmp_path):
    t = Tracer("m", directory=tmp_path)
    t.log("run_start", model="m", question="q", max_steps=5)
    assert "no run_end" in format_trace(t.path)

def test_unwritable_directory_does_not_crash(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    t = Tracer("m", directory=blocker)      # mkdir fails on a file path
    t.log("anything")                       # silently ignored
    assert t.enabled is False

def test_preview_truncates():
    assert len(preview("x" * 5000)) < 600