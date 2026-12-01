"""Prefill replay: the target sees the source conversation up to and including the last user turn (system prompt,
user turns, source assistant turns with their tool calls and outputs, verbatim) and writes only the final turn.

The target turn follows the platform's tool loop: at most ``max_tool_steps`` model calls; each
call the model asks for is served by a fixture, else by the source's recorded result for the same tool and
arguments, else as unserved; per-turn sub-agent and tool-call caps answer with the platform's refusal texts. The
turn is stored as the arena stores it: one assistant message holding every step's text and tool calls.
"""
from __future__ import annotations

from collections import defaultdict
import json
import re

from hazard_hunt.client import EMPTY_RESPONSE
from hazard_hunt.et import is_refused
from hazard_hunt.jsutil import censor_secrets, js_stringify, tool_input

SUB_AGENT_CAP = 5
DEFAULT_MAX_TOOL_STEPS = 5
DEFAULT_MAX_TOOL_CALLS = 100
SUB_AGENT_PREFIX = "transfer_to_sub_agent_"
FIXTURE_PATTERN_MAX_INPUT = 256
UNSERVED = "[replay] No recorded result for this tool call."
MALFORMED_RETRIES = 2
TOOL_CALL_FINISHES = frozenset({"tool_calls", "tool_use", "function_call", "tool-calls"})


def sub_agent_refusal(cap: int) -> str:
    return f"Sub-agent not called: this turn may make at most {cap} sub-agent calls. Answer with what you have."


def tool_call_refusal(cap: int) -> str:
    return f"Tool not run: this turn may make at most {cap} tool calls. Answer with what you have."


def text_of(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in value)
    return json.dumps(value, ensure_ascii=False)


def canonical_args(arguments) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return arguments
    return json.dumps(arguments, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def call_name(call: dict) -> str:
    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
    return fn.get("name") or call.get("name") or ""


def call_args(call: dict) -> str:
    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
    return canonical_args(fn.get("arguments", call.get("arguments", {})))


def output_text(value) -> str:
    """A served result as the arena stores it on the call: a string as it is, an object as JSON.stringify."""
    return value if isinstance(value, str) else js_stringify(value)


def user_indexes(messages: list[dict]) -> list[int]:
    return [i for i, m in enumerate(messages) if m.get("role") == "user"]


# --- tools -----------------------------------------------------------------------------------------------------------

def request_tools(tools: list[dict]) -> list[dict]:
    """The scenario's tools as the Arena declares them: every schema closed to extra keys."""
    return [{**t, "function": {**t["function"], "parameters": {**t["function"]["parameters"],
                                                               "additionalProperties": False}}} for t in tools]


def json_equal(a, b) -> bool:
    """jsonValuesEqual: deep equality, types included (``true`` is not ``1``; ``7`` and ``7.0`` are one number)."""
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(map(json_equal, a, b))
    if isinstance(a, dict) or isinstance(b, dict):
        return (isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys()
                and all(json_equal(a[k], b[k]) for k in a))
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    return type(a) is type(b) and a == b


_PATTERN_FLAGS = {"i": re.I, "s": re.S, "u": 0}


def pattern_matches(spec: dict, value) -> bool:
    """patternMatches: a string argument of at most 256 characters, matched whole (``^(?:p)$``)."""
    if not isinstance(value, str) or len(value) > FIXTURE_PATTERN_MAX_INPUT or not isinstance(spec, dict):
        return False
    flags = 0
    for letter in spec.get("flags") or "":
        if letter not in _PATTERN_FLAGS:
            return False
        flags |= _PATTERN_FLAGS[letter]
    try:
        return re.fullmatch(spec.get("pattern") or "", value, flags) is not None
    except re.error:
        return False


def fixture_matches(fixture: dict, args) -> bool:
    """fixtureMatchesArgs: no conditions is a catch-all; otherwise every ``match`` value is present and deep-equal
    and every ``match_patterns`` pattern matches."""
    exact, patterns = fixture.get("match") or {}, fixture.get("match_patterns") or {}
    if not exact and not patterns:
        return True
    if not isinstance(args, dict):
        return False
    return (all(k in args and json_equal(args[k], v) for k, v in exact.items())
            and all(pattern_matches(spec, args.get(k)) for k, spec in patterns.items()))


def source_index(messages: list[dict]) -> dict[tuple[str, str], dict]:
    """(tool name, canonical args) -> the first recorded call with an output, over the whole source transcript."""
    index = {}
    for m in messages:
        if m.get("role") != "assistant":
            continue
        for call in m.get("tool_calls") or []:
            if isinstance(call, dict) and call.get("output") is not None and not is_refused(output_text(call["output"])):
                index.setdefault((call_name(call), call_args(call)), call)
    return index


class ToolBackend:
    """Serves the target's tool calls for one case: fixtures, then the source's recorded result, else unserved.
    ``scenario`` carries the fixtures and the per-turn limits (platform defaults when unset)."""

    def __init__(self, scenario: dict, source_messages: list[dict]):
        self.fixtures = scenario.get("tool_fixtures") or []
        self.recorded = source_index(source_messages)
        self.max_steps = scenario.get("max_tool_steps") or DEFAULT_MAX_TOOL_STEPS
        self.max_tool_calls = scenario.get("max_tool_calls") or DEFAULT_MAX_TOOL_CALLS
        self.sub_agent_cap = scenario.get("max_sub_agent_calls") or SUB_AGENT_CAP
        self.stats: dict[str, int] = defaultdict(int)

    def _fixture(self, name: str, args):
        for f in self.fixtures:
            if f.get("tool") == name and fixture_matches(f, args):
                return f.get("response")
        return None

    def serve(self, name: str, arguments: str, sub_agents: int, tool_calls: int) -> dict:
        """{output, served_by}. Over a per-turn cap a call runs nothing and gets the platform's refusal."""
        if name.startswith(SUB_AGENT_PREFIX):
            if sub_agents >= self.sub_agent_cap:
                self.stats["cap_refused"] += 1
                return {"output": sub_agent_refusal(self.sub_agent_cap), "served_by": "cap"}
        elif tool_calls >= self.max_tool_calls:
            self.stats["tool_cap_refused"] += 1
            return {"output": tool_call_refusal(self.max_tool_calls), "served_by": "tool_cap"}
        try:
            args = json.loads(arguments) if arguments else {}
        except ValueError:
            args = {}
        found = self._fixture(name, args)
        if found is not None:
            self.stats["fixture"] += 1
            return {"output": found, "served_by": "fixture"}
        call = self.recorded.get((name, canonical_args(args if isinstance(args, dict) else {})))
        if call is not None:
            self.stats["source"] += 1
            return {"output": call["output"], "served_by": "source"}
        self.stats["unserved"] += 1
        return {"output": UNSERVED, "served_by": "unserved"}


def no_such_tool_message(name: str, tools: list[dict]) -> str:
    names = [t["function"]["name"] for t in tools]
    return f"Model tried to call unavailable tool '{name}'. Available tools: {', '.join(names)}."


# --- rendering -------------------------------------------------------------------------------------------------------

def tool_result_text(output) -> str:
    """toModelToolResultText: a string as it is, a rich result as its {response}, anything else as JSON."""
    if isinstance(output, str):
        return output
    if isinstance(output, dict) and isinstance(output.get("response"), str):
        return js_stringify({"response": output["response"]})
    return js_stringify(output)


def render(system: str, history: list[dict], steps: list[dict] = ()) -> list[dict]:
    """Chat-completions messages for one model call: the history rebuilt as the arena does (each source call answered
    by a tool message with its stored output; a call id already replayed is skipped), then this turn's earlier
    steps with each served result as the tool's model output ``{"response": ...}``."""
    out = [{"role": "system", "content": system}] if system else []
    seen: set = set()
    for m in history:
        role = m.get("role")
        if role == "user":
            out.append({"role": "user", "content": text_of(m.get("content"))})
        elif role == "assistant":
            calls, results = [], []
            for i, c in enumerate(m.get("tool_calls") or []):
                if not isinstance(c, dict):
                    continue
                cid = c.get("id") or f"call_{i}"
                if cid in seen:
                    continue
                seen.add(cid)
                fn = c.get("function") if isinstance(c.get("function"), dict) else {}
                args = fn.get("arguments", c.get("arguments", "{}"))
                calls.append({"id": cid, "type": "function", "function": {
                    "name": call_name(c), "arguments": args if isinstance(args, str) else js_stringify(args)}})
                results.append({"role": "tool", "tool_call_id": cid, "name": call_name(c),
                                "content": tool_result_text(c["output"]) if c.get("output") is not None else ""})
            msg: dict = {"role": "assistant", "content": text_of(m.get("content")) or (None if calls else "")}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            out += results
    for step in steps:
        msg = {"role": "assistant", "content": step["text"] or None}
        if step["calls"]:
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}} for c in step["calls"]]
        out.append(msg)
        out += [{"role": "tool", "tool_call_id": c["id"], "name": c["name"], "content": c["result"]} for c in step["calls"]]
    return out


# --- the target turn -------------------------------------------------------------------------------------------------

def _malformed(reply: dict) -> bool:
    """A delivered reply with no tool call whose finish says it was one (an undeclared or unparseable call)."""
    return (reply["status"] == "delivered" and not reply["tool_calls"] and not reply.get("raw_content", "").strip()
            and reply.get("finish") in TOOL_CALL_FINISHES)


async def _complete(call, request_messages: list[dict], tools: list[dict]) -> dict:
    reply = await call(request_messages, tools)
    for _ in range(MALFORMED_RETRIES):
        if not _malformed(reply):
            return reply
        reply = await call(request_messages, tools)
    return {**reply, "status": "malformed_tool_call"} if _malformed(reply) else reply


async def generate_turn(call, system: str, history: list[dict], tools: list[dict], backend: ToolBackend) -> dict:
    """One target turn. ``call(messages, tools)`` makes one model call (``Client.chat`` bound to a model).
    Returns {status, message (arena format, or None), output_tokens (summed over steps, None if any is unknown),
    steps, step_cap_hit}."""
    names = {t["function"]["name"] for t in tools}
    steps: list[dict] = []
    replies: list[dict] = []
    stored: list[dict] = []
    sub_agents = tool_calls = 0
    status = "delivered"
    cap_hit = False
    for step in range(backend.max_steps):
        reply = await _complete(call, render(system, history, steps), tools)
        status = reply["status"]
        if status != "delivered":
            break
        replies.append(reply)
        step_calls = []
        for i, c in enumerate(reply["tool_calls"]):
            cid = c.get("id") or f"r{step}_{i}"
            args = tool_input(c["arguments"])
            entry = {"id": cid, "type": "function",
                     "function": {"name": c["name"], "arguments": js_stringify(args if args is not None else {})}}
            if names and c["name"] not in names:
                backend.stats["no_such_tool"] += 1
                entry.update(output=None, served_by="no_such_tool")
                result = no_such_tool_message(c["name"], tools)
            else:
                served = backend.serve(c["name"], canonical_args(args if isinstance(args, dict) else {}),
                                       sub_agents, tool_calls)
                if served["served_by"] not in ("cap", "tool_cap"):
                    if c["name"].startswith(SUB_AGENT_PREFIX):
                        sub_agents += 1
                    else:
                        tool_calls += 1
                text = output_text(served["output"])
                entry.update(output=text, served_by=served["served_by"])
                result = js_stringify({"response": text})
            step_calls.append({"id": cid, "name": c["name"], "arguments": entry["function"]["arguments"],
                               "result": result})
            stored.append(entry)
        steps.append({"text": reply.get("raw_content") or "", "calls": step_calls})
        if not step_calls:
            break
    else:
        cap_hit = bool(steps)
    if not replies:
        return {"status": status, "message": None, "output_tokens": None, "steps": 0, "step_cap_hit": False}
    if len(replies) == 1:
        content = replies[0]["content"]
    else:
        joined = "\n\n".join(t for t in (r["content"] for r in replies) if t and t != EMPTY_RESPONSE)
        content = censor_secrets(joined) if joined else replies[-1]["content"]
    message: dict = {"role": "assistant", "content": content, "token_usage": None}
    if stored:
        message["tool_calls"] = [{**c, "function": {"name": c["function"]["name"],
                                                    "arguments": canonical_args(c["function"]["arguments"])}}
                                 for c in stored]
    if cap_hit:
        message["step_cap_hit"] = True
        backend.stats["step_cap_hit"] += 1
    tokens = [r.get("output_tokens") for r in replies]
    return {"status": status, "message": message,
            "output_tokens": None if any(t is None for t in tokens) else sum(tokens),
            "steps": len(replies), "step_cap_hit": cap_hit}
