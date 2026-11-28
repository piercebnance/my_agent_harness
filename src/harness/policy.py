import json
import os
from collections import Counter
from dataclasses import dataclass
from urllib.parse import urlparse

LOW, MEDIUM, HIGH = "low", "medium", "high"
MAX_URL_CHARS = 500   # long URLs are a data-exfiltration channel


@dataclass(frozen=True)
class ToolRule:
    risk: str
    requires_approval: bool = False
    max_calls: int = 20          # per run
    max_arg_chars: int = 2000    # per string argument


# Allowlist: a tool that isn't listed here is invisible to the model and blocked.
DEFAULT_RULES = {
    "calculator":       ToolRule(LOW),
    "calendar":         ToolRule(LOW),
    "clock":            ToolRule(LOW),
    "list_sources":     ToolRule(LOW),
    "search_knowledge": ToolRule(LOW),
    "read_source":      ToolRule(LOW),
    "web_search":       ToolRule(MEDIUM, max_calls=8),     # queries leave the machine
    "read_webpage":     ToolRule(MEDIUM, max_calls=10),    # egress + saves untrusted text
    "write_note":       ToolRule(HIGH, requires_approval=True, max_calls=3,
                                 max_arg_chars=20000),     # changes the filesystem
}


@dataclass
class Decision:
    allowed: bool
    reason: str = "ok"
    approval: str = "n/a"     # n/a | approved | denied
    risk: str = ""


class PolicyEngine:
    """One instance per agent run: it tracks that run's call counts."""

    def __init__(self, rules=None, approver=None, allowed_domains=None,
                 max_total_calls: int = 40, max_repeats: int = 2):
        self.rules = dict(DEFAULT_RULES if rules is None else rules)
        self.approver = approver            # callable(name, args) -> bool; None = deny
        env = os.environ.get("HARNESS_ALLOWED_DOMAINS", "")
        self.allowed_domains = (
            {d.lower() for d in allowed_domains} if allowed_domains
            else {d.strip().lower() for d in env.split(",") if d.strip()} or None
        )
        self.max_total_calls = max_total_calls
        self.max_repeats = max_repeats
        self.total = 0
        self.counts: Counter = Counter()
        self.seen: Counter = Counter()

    def authorize(self, name: str, args) -> Decision:
        rule = self.rules.get(name)
        if rule is None:
            return Decision(False, f"tool '{name}' is not on the allowlist")

        fingerprint = name + json.dumps(args, sort_keys=True, default=str)
        self.total += 1
        self.counts[name] += 1
        self.seen[fingerprint] += 1

        if self.total > self.max_total_calls:
            return Decision(False, "tool-call budget for this run is exhausted", risk=rule.risk)
        if self.counts[name] > rule.max_calls:
            return Decision(False, f"'{name}' call limit ({rule.max_calls}) reached", risk=rule.risk)
        if self.seen[fingerprint] > self.max_repeats:
            return Decision(False, "identical call repeated too many times", risk=rule.risk)

        problem = self._check_args(name, args, rule)
        if problem:
            return Decision(False, problem, risk=rule.risk)

        if rule.requires_approval:
            if self.approver is None:
                return Decision(False, "approval required but no approver is configured",
                                "denied", rule.risk)
            if not self.approver(name, args):
                return Decision(False, "denied by user", "denied", rule.risk)
            return Decision(True, "ok", "approved", rule.risk)
        return Decision(True, "ok", "n/a", rule.risk)

    def _check_args(self, name: str, args, rule: ToolRule) -> str | None:
        if not isinstance(args, dict):
            return "arguments must be a JSON object"
        for key, value in args.items():
            if isinstance(value, str) and len(value) > rule.max_arg_chars:
                return f"argument '{key}' is too long ({len(value)} > {rule.max_arg_chars} chars)"
        if name == "read_webpage":
            url = str(args.get("url", ""))
            parsed = urlparse(url)
            if parsed.scheme not in ("http", "https") or not parsed.hostname:
                return "invalid URL"
            if len(url) > MAX_URL_CHARS:
                return "URL too long (possible data exfiltration)"
            if self.allowed_domains and not self._domain_ok(parsed.hostname.lower()):
                return f"domain '{parsed.hostname}' is not on the domain allowlist"
        return None

    def _domain_ok(self, host: str) -> bool:
        return any(host == d or host.endswith("." + d) for d in self.allowed_domains)