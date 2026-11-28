from types import SimpleNamespace as NS

from src.harness import agent, tools
from src.harness.policy import DEFAULT_RULES, PolicyEngine
from src.harness.tracing import Tracer, read_trace


# ---------- policy engine ----------

def test_unknown_tool_is_denied():
    d = PolicyEngine().authorize("rm_everything", {})
    assert not d.allowed and "allowlist" in d.reason

def test_low_risk_tool_is_allowed():
    assert PolicyEngine().authorize("calculator", {"expression": "1+1"}).allowed

def test_high_risk_without_approver_is_denied():
    d = PolicyEngine().authorize("write_note", {"filename": "a.md", "content": "x"})
    assert not d.allowed and "approver" in d.reason

def test_approval_flow():
    args = {"filename": "a.md", "content": "x"}
    assert PolicyEngine(approver=lambda n, a: True).authorize("write_note", args).approval == "approved"
    d = PolicyEngine(approver=lambda n, a: False).authorize("write_note", args)
    assert not d.allowed and d.approval == "denied"

def test_total_budget():
    p = PolicyEngine(max_total_calls=3)
    results = [p.authorize("calculator", {"expression": f"{i}+1"}).allowed for i in range(5)]
    assert results == [True, True, True, False, False]

def test_per_tool_limit():
    p = PolicyEngine()
    for i in range(8):
        assert p.authorize("web_search", {"query": f"q{i}"}).allowed
    assert not p.authorize("web_search", {"query": "one more"}).allowed

def test_identical_calls_are_capped():
    p = PolicyEngine()
    outcomes = [p.authorize("calculator", {"expression": "1+1"}).allowed for _ in range(3)]
    assert outcomes == [True, True, False]

def test_oversized_argument_blocked():
    assert not PolicyEngine().authorize("calculator", {"expression": "1" * 5000}).allowed

def test_long_url_blocked_as_exfiltration():
    d = PolicyEngine().authorize("read_webpage", {"url": "https://example.com/?d=" + "A" * 600})
    assert not d.allowed and "too long" in d.reason

def test_non_http_url_blocked():
    assert not PolicyEngine().authorize("read_webpage", {"url": "file:///etc/passwd"}).allowed

def test_domain_allowlist():
    p = PolicyEngine(allowed_domains={"python.org"})
    assert p.authorize("read_webpage", {"url": "https://docs.python.org/3/"}).allowed
    assert not p.authorize("read_webpage", {"url": "https://evil.com/x"}).allowed
    assert not p.authorize("read_webpage", {"url": "https://notpython.org/"}).allowed

def test_every_registered_tool_has_a_rule():
    # a new tool without a rule is blocked at runtime; this makes that visible in CI
    assert set(tools.TOOLS) <= set(DEFAULT_RULES)


# ---------- write_note sandbox ----------

def test_write_note_sandbox(tmp_path, monkeypatch):
    notes = tmp_path / "notes"
    monkeypatch.setattr(tools, "NOTES_DIR", notes.resolve())
    assert "Error" in tools.write_note("../escape.md", "x")
    assert "Error" in tools.write_note(str(tmp_path / "abs.md"), "x")
    assert not (tmp_path / "escape.md").exists()
    assert "Error" in tools.write_note("script.py", "x")
    assert "Error" in tools.write_note("big.md", "x" * 30000)
    assert "Saved" in tools.write_note("ok.md", "hello")
    assert "Error" in tools.write_note("ok.md", "again")      # no overwrite


# ---------- SSRF ----------

def test_private_addresses_are_unsafe():
    for url in ["http://127.0.0.1/", "http://10.0.0.5/", "http://169.254.169.254/latest/meta-data",
                "file:///etc/passwd", "ftp://example.com/"]:
        assert tools._is_safe_url(url) is False, url

def test_redirect_to_internal_address_is_blocked(monkeypatch):
    monkeypatch.setattr(tools, "_is_safe_url", lambda u: "127.0.0.1" not in u)
    hop = NS(is_redirect=True, headers={"Location": "http://127.0.0.1/admin"})
    monkeypatch.setattr(tools.requests, "get", lambda *a, **k: hop)
    import pytest
    with pytest.raises(ValueError):
        tools._get_following_safe_redirects("https://public.example/")


# ---------- end to end through the agent loop ----------

class FakeClient:
    def __init__(self, responses):
        self._it = iter(responses)
        self.messages = self
    def create(self, **kwargs):
        return next(self._it)

def test_agent_blocks_unapproved_write(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "NOTES_DIR", tmp_path.resolve())
    call = NS(type="tool_use", id="t1", name="write_note",
              input={"filename": "x.md", "content": "hi"})
    fake = FakeClient([
        NS(stop_reason="tool_use", content=[call]),
        NS(stop_reason="end_turn", content=[NS(type="text", text="I couldn't save it.")]),
    ])
    monkeypatch.setattr(agent, "client", fake)
    tracer = Tracer("m", directory=tmp_path / "traces")

    agent.run_agent("save a note", tracer=tracer,
                    policy=PolicyEngine(approver=lambda n, a: False))

    assert not (tmp_path / "x.md").exists()
    events = read_trace(tracer.path)
    assert any(e["event"] == "policy" and not e["allowed"] for e in events)