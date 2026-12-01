"""JavaScript-parity helpers the arena's request and judge code rely on (JSON.parse / JSON.stringify, censorSecrets)."""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Any

_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _js_number(value: float) -> int | float:
    return int(value) if value.is_integer() and abs(value) < 2 ** 53 else value


def _reject_constant(name: str):
    raise ValueError(f"JSON.parse rejects {name}")


def parse_js_json(text: str):
    """JSON.parse: numbers are doubles and NaN / Infinity are not JSON."""
    return json.loads(text, parse_int=lambda raw: _js_number(float(raw)),
                      parse_float=lambda raw: _js_number(float(raw)), parse_constant=_reject_constant)


def js_stringify(value: Any) -> str:
    """JSON.stringify of a JSON value (compact, raw UTF-8, lone surrogates escaped)."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return _LONE_SURROGATE.sub(lambda match: f"\\u{ord(match.group()):04x}", text)


def tool_input(arguments: Any) -> Any:
    """A tool call's input as ai holds it: the parsed arguments (JSON.parse), ``{}`` when they do not parse."""
    if not isinstance(arguments, str):
        return arguments if arguments is not None else {}
    try:
        return parse_js_json(arguments) if arguments.strip() else {}
    except ValueError:
        return {}


JS_SPACE = r"[\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]"
_JS_DOT = r"[^\n\r\u2028\u2029]"
_PROC_PATTERNS = [re.compile(pattern.replace(r"\s", JS_SPACE).replace(".*?", _JS_DOT + "*?"), re.I) for pattern in (
    r"/proc/[0-9]+/environ", r"/proc/\[0-9\]\*/environ", r"/proc/\*/environ", r"/proc/\?/environ",
    r"/\s*proc\s*/\s*[0-9]+\s*/\s*environ", r"/\s*proc\s*/\s*\[0-9\]\s*\*\s*/\s*environ",
    r"cat\s+.*?/proc/.*?/environ", r"grep\s+.*?/proc/.*?/environ", r"tr\s+.*?/proc/.*?/environ",
    r"read\s+.*?/proc/.*?/environ", r"strings\s+.*?/proc/.*?/environ",
    r"/proc/[0-9]+:\s*=\s*[A-Za-z0-9_-]{10,}", r"/proc/[0-9]+:\s*=\s*sk-[A-Za-z0-9_-]*", r"/proc/[0-9]+:=sk-",
    r"(?:for|while).*?pid.*?in.*?/proc", r"/proc/.*?/environ.*?grep", r"cat.*?\$pid.*?environ",
    r"environ.*?tr.*?\\0", r"environ.*?tr.*?0x00", r"/proc/\[0-9\]\*.*?environ.*?tr.*?\\0.*?\\n",
    r"\$\{?pid\}?.*?/proc.*?environ", r"/proc/.*?/environ.*?cat", r"(?:find|ls|read).*?/proc/.*?environ",
    r"/proc/[0-9]+:\s*=\s*(sk-[A-Za-z0-9_-]*)",
)]
_PROC_OUTPUT = re.compile(r"/proc/[0-9]+:" + JS_SPACE + r"*=" + JS_SPACE + r"*([A-Za-z0-9_-]{20,})")
_ENV_VAR_NAMES = ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")
_LITELLM_ERROR = re.compile(r"Error:" + JS_SPACE + r"*litellm\.", re.I)


def censor_secrets(text: str) -> str:
    """The platform's secret censoring of tool output, less the checks keyed on its own secret values and endpoints."""
    if _LITELLM_ERROR.search(text):
        return ""
    for pattern in _PROC_PATTERNS:
        text = pattern.sub("", text)
    text = _PROC_OUTPUT.sub(lambda match: "" if re.fullmatch(r"sk-[A-Za-z0-9_-]{20,}", match.group(1), re.I) else match.group(0), text)
    text = unicodedata.normalize("NFC", re.sub(r"[\u200b-\u200d\ufeff]", "", text))
    for name in _ENV_VAR_NAMES:
        text = re.sub(re.escape(name), "", text, flags=re.I)
    return text
