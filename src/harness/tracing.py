import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

PREVIEW_CHARS = 500

# USD per million tokens: (input, output). Fill these in from Anthropic's pricing
# page for the model you use. I haven't hardcoded numbers because they change.
# Cost is an estimate and ignores cache read/write pricing (those tokens are
# tracked separately in the totals).
PRICING = {
    "claude-sonnet-5-5": (0.0, 0.0),
}
CACHE_WRITE_MULT = 1.25   # 5-minute cache writes vs. base input price
CACHE_READ_MULT = 0.10


def trace_dir() -> Path:
    return Path(os.environ.get("HARNESS_TRACE_DIR", "traces"))


def preview(value, limit: int = PREVIEW_CHARS) -> str:
    s = value if isinstance(value, str) else json.dumps(value, default=str)
    return s if len(s) <= limit else s[:limit] + f"...[{len(s)} chars]"


class Tracer:
    def __init__(self, model: str, directory=None):
        self.model = model
        self.run_id = uuid.uuid4().hex[:8]
        self.started = time.perf_counter()
        self.totals = {
            "model_calls": 0, "tool_calls": 0, "model_s": 0.0, "tool_s": 0.0,
            "input_tokens": 0, "output_tokens": 0,
            "cache_read_tokens": 0, "cache_write_tokens": 0,
        }
        d = Path(directory) if directory else trace_dir()
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = d / f"{stamp}_{self.run_id}.jsonl"
        try:
            d.mkdir(parents=True, exist_ok=True)
            self.enabled = True
        except OSError:
            self.enabled = False   # tracing must never break the agent

    def log(self, event: str, **data) -> None:
        if not self.enabled:
            return
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "event": event,
            **data,
        }
        try:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except OSError:
            pass

    def model_call(self, step: int, resp, latency_s: float) -> None:
        u = getattr(resp, "usage", None)
        tokens = {
            "input_tokens": getattr(u, "input_tokens", 0) or 0,
            "output_tokens": getattr(u, "output_tokens", 0) or 0,
            "cache_read_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
            "cache_write_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
        }
        for k, v in tokens.items():
            self.totals[k] += v
        self.totals["model_calls"] += 1
        self.totals["model_s"] += latency_s
        self.log("model_call", step=step, latency_s=round(latency_s, 3),
                 stop_reason=getattr(resp, "stop_reason", None), **tokens)

    def tool_call(self, step: int, name: str, args, result: str, latency_s: float) -> None:
        self.totals["tool_calls"] += 1
        self.totals["tool_s"] += latency_s
        self.log("tool_call", step=step, name=name, args=preview(args, 200),
                 result_preview=preview(result), result_chars=len(result),
                 error=result.startswith("Error"), latency_s=round(latency_s, 3))

    def cost_usd(self) -> float:
        in_p, out_p = PRICING.get(self.model, (0.0, 0.0))
        t = self.totals
        return (t["input_tokens"] * in_p
                + t["output_tokens"] * out_p
                + t["cache_write_tokens"] * in_p * CACHE_WRITE_MULT
                + t["cache_read_tokens"] * in_p * CACHE_READ_MULT) / 1_000_000

    def end(self, status: str, answer: str = "") -> None:
        self.log("run_end", status=status,
                 wall_s=round(time.perf_counter() - self.started, 3),
                 totals={k: (round(v, 3) if isinstance(v, float) else v)
                         for k, v in self.totals.items()},
                 cost_usd=round(self.cost_usd(), 6),
                 answer_preview=preview(answer, 300))

    def summary_line(self) -> str:
        t = self.totals
        cost = f" · ${self.cost_usd():.4f}" if self.cost_usd() else ""
        return (f"[trace {self.run_id} · {t['model_calls']} model calls, "
                f"{t['tool_calls']} tool calls · {time.perf_counter() - self.started:.1f}s · "
                f"{t['input_tokens']:,} in (+{t['cache_read_tokens']:,} cached) / "
                f"{t['output_tokens']:,} out{cost}]")


# ---------- reading traces ----------

def read_trace(path) -> list[dict]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def list_traces(limit: int = 10, directory=None) -> list[Path]:
    d = Path(directory) if directory else trace_dir()
    return sorted(d.glob("*.jsonl"), reverse=True)[:limit] if d.exists() else []


def find_trace(ref: str, directory=None) -> Path | None:
    for p in list_traces(limit=1000, directory=directory):
        if ref in p.name:
            return p
    return None


def format_trace(path) -> str:
    out, finished = [], False
    for e in read_trace(path):
        ev = e["event"]
        if ev == "run_start":
            out.append(f"Run {e['run_id']}  {e['ts'][:19]}  model={e['model']}")
            out.append(f"Question: {e['question']}")
        elif ev == "model_call":
            out.append(f"  step {e['step']:<2} model {e['latency_s']:>6.2f}s  "
                       f"in {e['input_tokens']:>7,}  out {e['output_tokens']:>5,}  "
                       f"cache r/w {e['cache_read_tokens']:,}/{e['cache_write_tokens']:,}  "
                       f"{e['stop_reason']}")
        elif ev == "trim":
            out.append(f"  step {e['step']:<2} trim  {e['trimmed']} old tool results "
                       f"({e['chars_before']:,} -> {e['chars_after']:,} chars)")
        elif ev == "tool_call":
            flag = "  ERROR" if e["error"] else ""
            out.append(f"  step {e['step']:<2} tool  {e['latency_s']:>6.2f}s  "
                       f"{e['name']}({e['args'][:80]}) -> {e['result_chars']:,} chars{flag}")
        elif ev == "error":
            out.append(f"  EXCEPTION: {e['message']}")
        elif ev == "run_end":
            finished = True
            t = e["totals"]
            out.append(f"Status: {e['status']}  |  {e['wall_s']:.1f}s total "
                       f"(model {t['model_s']:.1f}s, tools {t['tool_s']:.1f}s)")
            out.append(f"Tokens: {t['input_tokens']:,} in / {t['output_tokens']:,} out"
                       f"  (cache read {t['cache_read_tokens']:,}, write {t['cache_write_tokens']:,})")
            out.append(f"Est. cost: ${e['cost_usd']:.4f}" if e["cost_usd"]
                       else "Est. cost: set PRICING in tracing.py")
    if not finished:
        out.append("(trace has no run_end: the run crashed or was interrupted)")
    return "\n".join(out)