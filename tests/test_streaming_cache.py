from types import SimpleNamespace as NS

from src.harness import agent, tracing
from src.harness.context import Conversation
from src.harness.tracing import Tracer


def final(text):
    usage = NS(input_tokens=10, output_tokens=5,
               cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return NS(stop_reason="end_turn", content=[NS(type="text", text=text)], usage=usage)


class RecordingClient:
    def __init__(self, responses):
        self._it = iter(responses)
        self.calls = []
        self.messages = self
    def create(self, **kwargs):
        self.calls.append(kwargs)
        return next(self._it)


class FakeStream:
    def __init__(self, resp, chunks):
        self._resp, self.text_stream = resp, iter(chunks)
    def __enter__(self):
        return self
    def __exit__(self, *exc):
        return False
    def get_final_message(self):
        return self._resp


class StreamClient:
    def __init__(self, resp, chunks):
        self._resp, self._chunks = resp, chunks
        self.messages = self
    def stream(self, **kwargs):
        return FakeStream(self._resp, self._chunks)


def test_request_carries_cache_markers(monkeypatch):
    client = RecordingClient([final("ok")])
    monkeypatch.setattr(agent, "client", client)
    agent.run_agent("hi")
    call = client.calls[0]
    assert call["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert call["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in agent.TOOLS["calculator"]["schema"]    # originals untouched
    assert call["messages"][-1]["content"][-1]["cache_control"]


def test_conversation_carries_history(monkeypatch):
    client = RecordingClient([final("a1"), final("a2")])
    monkeypatch.setattr(agent, "client", client)
    convo = Conversation()
    agent.run_agent("q1", conversation=convo)
    agent.run_agent("q2", conversation=convo)
    msgs = client.calls[1]["messages"]
    assert msgs[0]["content"] == "q1" and msgs[1]["content"] == "a1"


def test_streaming_emits_text_and_returns_answer(monkeypatch):
    monkeypatch.setattr(agent, "client", StreamClient(final("Hello world"), ["Hello ", "world"]))
    events = []
    answer = agent.run_agent("hi", emit=lambda ev, **d: events.append((ev, d)))
    assert answer == "Hello world"
    assert [d["text"] for ev, d in events if ev == "text"] == ["Hello ", "world"]


def test_cost_prices_cache_reads_at_a_discount(monkeypatch, tmp_path):
    monkeypatch.setitem(tracing.PRICING, "m", (10.0, 0.0))          # $10 per million input tokens
    t = Tracer("m", directory=tmp_path)
    t.totals.update(cache_read_tokens=1_000_000)
    assert abs(t.cost_usd() - 1.0) < 1e-9                           # 0.1 x $10