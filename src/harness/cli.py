import json
import sys
from . import rag
from .agent import run_agent
from .agent import MODEL, client, run_agent
from .tracing import Tracer, find_trace, format_trace, list_traces
from .policy import PolicyEngine
from .context import Conversation, make_summarizer

HELP = """Commands:
  /ingest <path>   add a file or folder (.md .txt .rst .py .pdf)
  /sources         list what's in the knowledge base
  /forget <path>   remove a source (use the path shown by /sources)
  /help            show this message
  /trace [list|<id>]   show the latest run's timeline, list recent runs, or open one by id
  exit             quit"""


def handle_command(line: str, conversation: Conversation) -> None:
    cmd, _, arg = line.partition(" ")
    arg = arg.strip().strip('"').strip("'")   # drag-and-drop adds quotes

    if cmd == "/ingest":
        if not arg:
            print("Usage: /ingest <path>")
            return
        try:
            r = rag.ingest_path(arg)
        except FileNotFoundError as e:
            print(e)
            return
        print(f"Ingested {r['files']} file(s), {r['chunks']} chunks.")
        for s in r["skipped"]:
            print(f"  skipped: {s}")
    elif cmd == "/sources":
        print(rag.list_sources_text())
    elif cmd == "/forget":
        rag.forget(arg)
        print(f"Removed {arg}")
    elif cmd == "/trace":
        if arg == "list":
            paths = list_traces()
            print("\n".join(p.name for p in paths) or "No traces yet.")
        else:
            path = find_trace(arg) if arg else next(iter(list_traces(1)), None)
            print(format_trace(path) if path else "No traces yet.")
    elif cmd == "/reset":
        conversation.clear()
        print("Conversation cleared.")
    else:
        print(HELP)

def emit(event: str, **d) -> None:
    if event == "text":
        print(d["text"], end="", flush=True)
    elif event == "tool_start":
        print(f"\n  [tool] {d['name']} {json.dumps(d['args'])[:100]}", flush=True)
    elif event == "tool_end":
        print(f"         done: {d['chars']:,} chars in {d['latency_s']:.1f}s", flush=True)
    elif event == "tool_denied":
        print(f"         blocked: {d['reason']}", flush=True)
    elif event == "trim":
        print(f"  [context] trimmed {d['trimmed']} old tool results", flush=True)

def cli_approver(name: str, args: dict) -> bool:
    print(f"\n!! The agent wants to run a HIGH-RISK tool: {name}")
    shown = json.dumps(args, indent=2)
    print(shown[:1500] + ("\n...[truncated]" if len(shown) > 1500 else ""))
    return input("Allow this once? [y/N] ").strip().lower() == "y"

if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")      # never crash on an odd character
    print(HELP)
    conversation = Conversation(summarizer=make_summarizer(client, MODEL))
    while True:
        q = input("you> ").strip()
        if q in {"exit", "quit"}:
            break
        if not q:
            continue
        if q.startswith("/"):
            handle_command(q, conversation)
        else:
            tracer = Tracer(MODEL)
            run_agent(q, tracer=tracer, policy=PolicyEngine(approver=cli_approver),
                      conversation=conversation, emit=emit)
            print("\n" + tracer.summary_line())
        