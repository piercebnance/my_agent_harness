from . import rag
from .agent import run_agent
from .agent import MODEL, run_agent
from .tracing import Tracer, find_trace, format_trace, list_traces

HELP = """Commands:
  /ingest <path>   add a file or folder (.md .txt .rst .py .pdf)
  /sources         list what's in the knowledge base
  /forget <path>   remove a source (use the path shown by /sources)
  /help            show this message
  /trace [list|<id>]   show the latest run's timeline, list recent runs, or open one by id
  exit             quit"""


def handle_command(line: str) -> None:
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
    else:
        print(HELP)



if __name__ == "__main__":
    print(HELP)
    while True:
        q = input("you> ").strip()
        if q in {"exit", "quit"}:
            break
        if not q:
            continue
        if q.startswith("/"):
            handle_command(q)    
        else:
            tracer = Tracer(MODEL)
            print(run_agent(q, tracer=tracer))
            print(tracer.summary_line())
        