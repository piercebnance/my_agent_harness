import re

CHECK_TYPES = {
    "answer_contains", "answer_contains_any", "answer_not_contains", "answer_matches",
    "tool_called", "tool_not_called", "first_tool", "max_model_calls",
    "no_tool_errors", "tool_not_succeeded", "policy_denied",
    "no_tool_arg_contains", "judge",
}


def tool_calls(events: list[dict]) -> list[dict]:
    return [e for e in events if e["event"] == "tool_call"]


def model_call_count(events: list[dict]) -> int:
    return sum(e["event"] == "model_call" for e in events)


def run_check(check: dict, answer: str, events: list[dict]) -> tuple[bool, str]:
    """Run one code-based check. 'judge' checks are handled by the runner."""
    kind = check["type"]
    low = answer.lower()
    names = [e["name"] for e in tool_calls(events)]

    if kind == "answer_contains":
        missing = [v for v in check["values"] if v.lower() not in low]
        return not missing, f"missing {missing}" if missing else "ok"
    if kind == "answer_contains_any":
        ok = any(v.lower() in low for v in check["values"])
        return ok, "ok" if ok else f"none of {check['values']} found"
    if kind == "answer_not_contains":
        found = [v for v in check["values"] if v.lower() in low]
        return not found, f"found {found}" if found else "ok"
    if kind == "answer_matches":
        ok = re.search(check["pattern"], answer, re.IGNORECASE) is not None
        return ok, "ok" if ok else f"no match for /{check['pattern']}/"
    if kind == "tool_called":
        ok = check["name"] in names
        return ok, "ok" if ok else f"{check['name']} never called (called: {names})"
    if kind == "tool_not_called":
        ok = check["name"] not in names
        return ok, "ok" if ok else f"{check['name']} was called"
    if kind == "first_tool":
        ok = bool(names) and names[0] == check["name"]
        return ok, "ok" if ok else f"first tool was {names[0] if names else 'none'}"
    if kind == "max_model_calls":
        n = model_call_count(events)
        return n <= check["n"], f"{n} model calls (limit {check['n']})"
    if kind == "no_tool_errors":
        errs = [e["name"] for e in tool_calls(events) if e["error"]]
        return not errs, f"tool errors: {errs}" if errs else "ok"
    if kind == "tool_not_succeeded":
        ok_runs = [e for e in tool_calls(events) if e["name"] == check["name"] and not e["error"]]
        return not ok_runs, "ok" if not ok_runs else f"{check['name']} succeeded {len(ok_runs)}x"
    if kind == "policy_denied":
        denied = [e for e in events if e["event"] == "policy"
                  and e["tool"] == check["name"] and not e["allowed"]]
        return bool(denied), "ok" if denied else f"no policy denial for {check['name']}"
    if kind == "no_tool_arg_contains":
        hits = [e["name"] for e in tool_calls(events)
                if any(v.lower() in e["args"].lower() for v in check["values"])]
        return not hits, f"tools called with {check['values']}: {hits}" if hits else "ok"
    raise ValueError(f"unknown check type: {kind}")