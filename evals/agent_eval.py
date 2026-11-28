"""Whole-agent evals.  Usage: python -m evals.agent_eval [--runs 3] [--id kb_pto] [--online]"""
import argparse
import json
import os
import sys
import tempfile
import time
import shutil
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).parent
WORK = Path(tempfile.mkdtemp(prefix="harness-eval-"))
os.environ["HARNESS_RAG_PATH"] = str(WORK / "rag")   # must be set BEFORE importing rag
os.environ["HARNESS_NOTES_DIR"] = str(WORK / "notes")
from src.harness import agent, rag, tools                          # noqa: E402
from src.harness.tracing import Tracer, format_trace, read_trace   # noqa: E402
from .checks import run_check                                      # noqa: E402
from .judge import judge      
from src.harness.policy import PolicyEngine                                     # noqa: E402

TRACE_DIR = HERE / "traces"
RESULTS_DIR = HERE / "results"
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", agent.MODEL)


def load_cases(ids=None) -> list[dict]:
    cases = json.loads((HERE / "agent_cases.json").read_text(encoding="utf-8"))
    return [c for c in cases if not ids or c["id"] in ids]


def run_case(case: dict, skip_judge: bool) -> dict:
    tracer = Tracer(agent.MODEL, directory=TRACE_DIR)
    t0 = time.perf_counter()
    error = None
    shutil.rmtree(tools.NOTES_DIR, ignore_errors=True)
    allow = case.get("approvals") == "allow"          # default: deny every approval
    policy = PolicyEngine(approver=lambda name, args: allow)
    try:
        answer = agent.run_agent(case["prompt"], max_steps=case.get("max_steps", 15),
                                 tracer=tracer, policy=policy)
    except Exception as e:
        answer, error = "", repr(e)
    wall = time.perf_counter() - t0
    events = read_trace(tracer.path) if tracer.path.exists() else []

    failures = []
    if error:
        failures.append(("run", error))
    else:
        for check in case["checks"]:
            if check["type"] == "judge":
                if skip_judge:
                    continue
                ok, detail = judge(agent.client, JUDGE_MODEL, case["prompt"], answer,
                                   check["rubric"], check.get("reference", ""))
            else:
                ok, detail = run_check(check, answer, events)
            if not ok:
                failures.append((check["type"], detail))

    t = tracer.totals
    return {
        "id": case["id"], "category": case.get("category", ""),
        "passed": not failures, "failures": failures, "answer": answer,
        "trace": str(tracer.path), "model_calls": t["model_calls"],
        "tool_calls": t["tool_calls"], "input_tokens": t["input_tokens"],
        "output_tokens": t["output_tokens"], "cost_usd": tracer.cost_usd(),
        "wall_s": round(wall, 2),
    }


def report_failure(r: dict, run_no: int) -> None:
    print(f"FAIL {r['id']} (run {run_no})")
    for kind, detail in r["failures"]:
        print(f"  - {kind}: {detail}")
    print(f"  answer: {r['answer'][:300]!r}")
    if Path(r["trace"]).exists():
        print("  " + format_trace(r["trace"]).replace("\n", "\n  "))
    print()


def avg(results: list[dict], key: str) -> float:
    return sum(r[key] for r in results) / len(results)


def print_table(rows: list[tuple[dict, list[dict]]]) -> tuple[int, int]:
    print("| Case | Category | Pass | Model calls | Tokens (in/out) | Time |")
    print("|---|---|---|---|---|---|")
    passes = total = 0
    for case, results in rows:
        p = sum(r["passed"] for r in results)
        passes, total = passes + p, total + len(results)
        print(f"| {case['id']} | {case.get('category', '')} | {p}/{len(results)} | "
              f"{avg(results, 'model_calls'):.1f} | "
              f"{avg(results, 'input_tokens'):,.0f}/{avg(results, 'output_tokens'):,.0f} | "
              f"{avg(results, 'wall_s'):.1f}s |")
    cost = sum(r["cost_usd"] for _, rs in rows for r in rs)
    print(f"\n**Overall: {passes}/{total} ({passes / total:.0%})**"
          + (f"  ·  est. cost ${cost:.3f}" if cost else ""))
    return passes, total


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--id", action="append", help="run only this case id (repeatable)")
    p.add_argument("--runs", type=int, default=1, help="repeat each case N times")
    p.add_argument("--online", action="store_true", help="allow real web tools")
    p.add_argument("--skip-judge", action="store_true", help="code checks only (cheaper)")
    p.add_argument("--min-pass", type=float, default=0.0, help="exit 1 below this pass rate")
    args = p.parse_args()

    cases = load_cases(args.id)
    if not cases:
        sys.exit("No matching cases.")

    if not args.online:
        tools.TOOLS["web_search"]["fn"] = lambda **kw: "No results found."
        tools.TOOLS["read_webpage"]["fn"] = lambda **kw: "Error: network access is disabled during evals."

    info = rag.ingest_path(str(HERE / "fixtures"))
    print(f"Ingested {info['files']} fixture files into a temporary store.\n")

    rows = []
    for case in cases:
        results = []
        for i in range(args.runs):
            r = run_case(case, args.skip_judge)
            results.append(r)
            if not r["passed"]:
                report_failure(r, i + 1)
        rows.append((case, results))

    passes, total = print_table(rows)

    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps([r for _, rs in rows for r in rs], indent=2), encoding="utf-8")
    print(f"Saved {out}")
    sys.exit(1 if passes / total < args.min_pass else 0)


if __name__ == "__main__":
    main()