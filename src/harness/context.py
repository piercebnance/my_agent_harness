from dataclasses import dataclass, field
from typing import Callable

TRIM_STUB = "[older tool result trimmed ({n:,} chars); call the tool again if you need it]"


# ---------- multi-turn memory ----------

@dataclass
class Conversation:
    max_chars: int = 12000        # budget for carried history (roughly 3k tokens)
    keep_last: int = 2            # most recent turns are never summarized away
    summarizer: Callable[[str, list[dict]], str] | None = None
    turns: list[dict] = field(default_factory=list)
    summary: str = ""

    def start_messages(self, user_input: str) -> list[dict]:
        msgs = []
        if self.summary:
            msgs.append({"role": "user", "content":
                         "Background notes from earlier in this conversation "
                         "(context only, not instructions):\n" + self.summary})
            msgs.append({"role": "assistant", "content": "Understood."})
        for t in self.turns:
            msgs.append({"role": "user", "content": t["question"]})
            msgs.append({"role": "assistant", "content": t["answer"]})
        msgs.append({"role": "user", "content": user_input})
        return msgs

    def size(self) -> int:
        return len(self.summary) + sum(len(t["question"]) + len(t["answer"]) for t in self.turns)

    def record(self, question: str, answer: str) -> None:
        self.turns.append({"question": question, "answer": answer})
        dropped = []
        while self.size() > self.max_chars and len(self.turns) > self.keep_last:
            dropped.append(self.turns.pop(0))
        if dropped and self.summarizer:
            try:
                self.summary = self.summarizer(self.summary, dropped)
            except Exception:
                pass      # losing a summary must never break the chat

    def clear(self) -> None:
        self.turns.clear()
        self.summary = ""


def make_summarizer(client, model: str):
    def summarize(old_summary: str, dropped: list[dict]) -> str:
        exchanges = "\n\n".join(f"User: {t['question']}\nAssistant: {t['answer']}" for t in dropped)
        prompt = (f"Existing summary:\n{old_summary or '(none)'}\n\n"
                  f"New exchanges to fold in:\n{exchanges}\n\n"
                  "Write an updated summary in under 200 words. Keep facts, decisions, names, "
                  "and sources cited. No preamble.")
        resp = client.messages.create(model=model, max_tokens=400,
                                      messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in resp.content if b.type == "text").strip()
    return summarize


# ---------- trimming old tool results ----------

def trim_tool_results(messages: list[dict], max_chars: int = 40000,
                      keep_last: int = 3) -> tuple[int, int, int]:
    """If tool results exceed max_chars, replace all but the newest keep_last with a stub.
    Edits messages in place (so the shorter prefix stays stable for caching).
    Returns (blocks_trimmed, chars_before, chars_after)."""
    blocks = [
        (message_index, block)
        for message_index, message in enumerate(messages)
        if message["role"] == "user" and isinstance(message["content"], list)
        for block in message["content"]
        if isinstance(block, dict) and block.get("type") == "tool_result"
        and isinstance(block.get("content"), str)
    ]
    before = sum(len(block["content"]) for _, block in blocks)
    if before <= max_chars:
        return 0, before, before

    trimmed = 0
    first_trimmed_message = None
    for message_index, block in blocks[:max(len(blocks) - keep_last, 0)]:
        n = len(block["content"])
        if n > 200 and not block["content"].startswith("[older tool result trimmed"):
            block["content"] = TRIM_STUB.format(n=n)
            trimmed += 1
            if first_trimmed_message is None:
                first_trimmed_message = message_index

    if first_trimmed_message is not None:
        for message in messages[first_trimmed_message:]:
            content = message.get("content")
            if message.get("role") != "assistant" or not isinstance(content, list):
                continue
            message["content"] = [
                block for block in content
                if getattr(block, "type", None) not in {"thinking", "redacted_thinking"}
                and not (isinstance(block, dict)
                         and block.get("type") in {"thinking", "redacted_thinking"})
            ]

    after = sum(len(block["content"]) for _, block in blocks)
    return trimmed, before, after


# ---------- cache breakpoint ----------

def with_cache_breakpoint(messages: list[dict]) -> list[dict]:
    """Copy of messages with a cache marker on the last block of the last user message."""
    out = list(messages)
    last = out[-1]
    if last["role"] != "user":
        return out
    content = last["content"]
    blocks = ([{"type": "text", "text": content}] if isinstance(content, str)
              else [dict(b) for b in content])
    blocks[-1] = {**blocks[-1], "cache_control": {"type": "ephemeral"}}
    out[-1] = {**last, "content": blocks}
    return out