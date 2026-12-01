"""JavaScript semantics the platform judges rely on, reproduced in Python.

The platform (TypeScript on V8) evaluates judge configs with
``JSON.parse``, ``String(x)``, ``JSON.stringify`` and ``new RegExp(p).test(s)``.
Python's ``json``, ``str`` and ``re`` differ from those in ways that matter for
exact parity:

* JS strings are UTF-16: ``.length`` and regex quantifiers count code units, so
  an astral character (most emoji) counts twice. Python counts code points.
* JS ``$`` without the ``m`` flag matches only at the end of input; Python's
  ``$`` also matches before a final newline.
* JS ``.`` excludes ``\\n \\r \\u2028 \\u2029``; Python's excludes only ``\\n``.
* JS ``\\d \\w \\b`` are ASCII-only and JS ``\\s`` is a fixed Unicode set;
  Python's are Unicode-aware with a different whitespace set.
* JS (Annex B) treats ``\\Z``, ``\\A`` and ``x{,5}`` as literals; Python does not.
* ``JSON.parse`` rejects ``NaN``/``Infinity``; Python's ``json`` accepts them.

``js_regex_test`` translates a pattern into a Python pattern that runs over the
subject's UTF-16 code units. It supports the subset of JS regex syntax judge
configs use; anything outside it raises :class:`UnsupportedJsRegex` rather than
guessing, and a pattern V8 would reject raises :class:`JsRegexSyntaxError`.
"""

from __future__ import annotations

from decimal import Decimal
import json
import math
import re
from functools import lru_cache

__all__ = [
    "JsTypeError",
    "JsSyntaxError",
    "JsRegexSyntaxError",
    "UnsupportedJsRegex",
    "UNDEFINED",
    "js_json_parse",
    "js_string",
    "js_json_stringify",
    "js_number_to_string",
    "js_truthy",
    "utf16_len",
    "to_code_units",
    "js_regex_test",
    "compile_js_regex",
]


class JsTypeError(Exception):
    """A TypeError the JS code would throw (caught by the judge's try/catch)."""


class JsSyntaxError(Exception):
    """A SyntaxError from ``JSON.parse``."""


class JsRegexSyntaxError(Exception):
    """``new RegExp(pattern)`` would throw in V8 (the pattern does not compile)."""


class UnsupportedJsRegex(Exception):
    """The pattern uses JS regex syntax this translator does not reproduce."""


class _Undefined:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "undefined"

    def __bool__(self) -> bool:
        return False


UNDEFINED = _Undefined()


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #

def js_truthy(value) -> bool:
    """JS truthiness: [] and {} are truthy, 0/""/null/undefined/NaN are not."""
    if value is None or value is UNDEFINED:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return not (value == 0 or (isinstance(value, float) and math.isnan(value)))
    if isinstance(value, str):
        return value != ""
    return True


def _reject_constant(name):
    raise JsSyntaxError(f"Unexpected token {name} in JSON")


def js_json_parse(text: str):
    """``JSON.parse(text)``: strict JSON, numbers as Python int/float.

    Integers keep Python precision here; :func:`js_number_to_string` rounds
    them to doubles when they are rendered, which is the only place the
    difference could show.
    """
    if not isinstance(text, str):
        raise TypeError("js_json_parse expects the already-stringified text")
    try:
        return json.loads(text, parse_constant=_reject_constant)
    except JsSyntaxError:
        raise
    except (json.JSONDecodeError, RecursionError) as error:
        raise JsSyntaxError(str(error)) from None


def _to_double(value) -> float:
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, int):
        try:
            return float(value)
        except OverflowError:
            return math.inf if value > 0 else -math.inf
    return float(value)


def js_number_to_string(value) -> str:
    """``Number.prototype.toString()`` for a finite or non-finite double."""
    number = _to_double(value)
    if math.isnan(number):
        return "NaN"
    if math.isinf(number):
        return "Infinity" if number > 0 else "-Infinity"
    if number == 0:
        return "0"
    sign = "-" if number < 0 else ""
    # repr gives the shortest round-tripping digits, as ECMAScript requires.
    parts = Decimal(repr(abs(number))).normalize().as_tuple()
    digits = "".join(str(d) for d in parts.digits)
    exponent = parts.exponent + len(digits)  # value = 0.<digits> * 10**exponent
    k, n = len(digits), exponent
    if k <= n <= 21:
        out = digits + "0" * (n - k)
    elif 0 < n <= 21:
        out = digits[:n] + "." + digits[n:]
    elif -6 < n <= 0:
        out = "0." + "0" * (-n) + digits
    else:
        e = n - 1
        exp = ("+" if e >= 0 else "-") + str(abs(e))
        out = (digits if k == 1 else digits[0] + "." + digits[1:]) + "e" + exp
    return sign + out


def js_string(value) -> str:
    """``String(value)`` for values ``JSON.parse`` can produce (plus undefined)."""
    if value is UNDEFINED:
        return "undefined"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return js_number_to_string(value)
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ",".join(
            "" if item is None or item is UNDEFINED else js_string(item) for item in value
        )
    if isinstance(value, dict):
        return "[object Object]"
    raise TypeError(f"js_string: unsupported type {type(value).__name__}")


_ARRAY_INDEX = re.compile(r"^(?:0|[1-9][0-9]*)$")


def _js_key_order(keys):
    """Own-property order of a JS object: array-index keys ascending, then
    the rest in insertion order."""
    index_keys = [k for k in keys if _ARRAY_INDEX.match(k) and int(k) < 2**32 - 1]
    other = [k for k in keys if k not in set(index_keys)]
    return sorted(index_keys, key=int) + other


def _json_quote(text: str) -> str:
    out = ['"']
    for ch in text:
        code = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\b":
            out.append("\\b")
        elif ch == "\f":
            out.append("\\f")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif code < 0x20 or 0xD800 <= code <= 0xDFFF:
            # Well-formed JSON.stringify escapes lone surrogates (Python str
            # cannot hold a valid pair as two chars, so any surrogate is lone).
            out.append("\\u%04x" % code)
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def js_json_stringify(value) -> str:
    """``JSON.stringify(value)`` (no indent) for ``JSON.parse`` output."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        number = _to_double(value)
        if math.isnan(number) or math.isinf(number):
            return "null"
        return js_number_to_string(value)
    if isinstance(value, str):
        return _json_quote(value)
    if isinstance(value, list):
        return "[" + ",".join(
            "null" if item is UNDEFINED else js_json_stringify(item) for item in value
        ) + "]"
    if isinstance(value, dict):
        parts = []
        for key in _js_key_order(list(value.keys())):
            item = value[key]
            if item is UNDEFINED:
                continue
            parts.append(_json_quote(key) + ":" + js_json_stringify(item))
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"js_json_stringify: unsupported type {type(value).__name__}")


def to_code_units(text: str) -> str:
    """The string as UTF-16 code units, one Python char per unit.

    Astral characters become surrogate pairs; lone surrogates stay as they are.
    """
    if all(ord(ch) < 0x10000 for ch in text):
        return text
    raw = text.encode("utf-16-le", "surrogatepass")
    return "".join(
        chr(raw[i] | (raw[i + 1] << 8)) for i in range(0, len(raw), 2)
    )


def utf16_len(text: str) -> int:
    """JS ``string.length``."""
    return len(text) + sum(1 for ch in text if ord(ch) >= 0x10000)


# --------------------------------------------------------------------------- #
# Regex translation (JS non-unicode mode, Annex B) -> Python re over code units
# --------------------------------------------------------------------------- #

# ECMAScript WhiteSpace + LineTerminator, as \s matches them.
_JS_SPACE_RANGES = [
    (0x09, 0x0D), (0x20, 0x20), (0xA0, 0xA0), (0x1680, 0x1680),
    (0x2000, 0x200A), (0x2028, 0x2029), (0x202F, 0x202F), (0x205F, 0x205F),
    (0x3000, 0x3000), (0xFEFF, 0xFEFF),
]
_JS_DIGIT_RANGES = [(0x30, 0x39)]
_JS_WORD_RANGES = [(0x30, 0x39), (0x41, 0x5A), (0x5F, 0x5F), (0x61, 0x7A)]
_JS_LINE_TERMINATORS = [(0x0A, 0x0A), (0x0D, 0x0D), (0x2028, 0x2029)]
_MAX_UNIT = 0xFFFF


def _complement(ranges):
    out, start = [], 0
    for lo, hi in sorted(ranges):
        if lo > start:
            out.append((start, lo - 1))
        start = max(start, hi + 1)
    if start <= _MAX_UNIT:
        out.append((start, _MAX_UNIT))
    return out


def _ranges_to_class_body(ranges) -> str:
    parts = []
    for lo, hi in sorted(ranges):
        if lo == hi:
            parts.append("\\u%04x" % lo if lo > 0xFF else "\\x%02x" % lo)
        else:
            a = "\\u%04x" % lo if lo > 0xFF else "\\x%02x" % lo
            b = "\\u%04x" % hi if hi > 0xFF else "\\x%02x" % hi
            parts.append(a + "-" + b)
    return "".join(parts)


def _class(ranges) -> str:
    if not ranges:
        return "(?!)"
    return "[" + _ranges_to_class_body(ranges) + "]"


_CLASS_ESCAPES = {
    "d": _JS_DIGIT_RANGES,
    "D": _complement(_JS_DIGIT_RANGES),
    "w": _JS_WORD_RANGES,
    "W": _complement(_JS_WORD_RANGES),
    "s": _JS_SPACE_RANGES,
    "S": _complement(_JS_SPACE_RANGES),
}
_CONTROL_ESCAPES = {"t": 0x09, "n": 0x0A, "v": 0x0B, "f": 0x0C, "r": 0x0D}
_HEX = "0123456789abcdefABCDEF"


class _Translator:
    """Recursive-descent translator for a JS (non-u) pattern."""

    def __init__(self, pattern: str, flags: str):
        self.p = pattern
        self.i = 0
        self.dotall = "s" in flags
        self.multiline = "m" in flags
        self.group_count = 0
        self.group_names: list[str] = []

    # -- helpers ---------------------------------------------------------
    def peek(self, offset=0):
        j = self.i + offset
        return self.p[j] if j < len(self.p) else None

    def eof(self):
        return self.i >= len(self.p)

    # -- grammar ---------------------------------------------------------
    def translate(self) -> str:
        out = self.disjunction()
        if not self.eof():
            # Only an unmatched ")" can stop the top-level disjunction.
            raise JsRegexSyntaxError("Unmatched ')'")
        return out

    def disjunction(self) -> str:
        alternatives = [self.alternative()]
        while self.peek() == "|":
            self.i += 1
            alternatives.append(self.alternative())
        return "|".join(alternatives)

    def alternative(self) -> str:
        parts = []
        while not self.eof() and self.peek() not in ("|", ")"):
            parts.append(self.term())
        return "".join(parts)

    def term(self) -> str:
        ch = self.peek()
        # Assertions
        if ch == "^":
            self.i += 1
            return "(?:\\A|(?<=[\\n\\r\\u2028\\u2029]))" if self.multiline else "^"
        if ch == "$":
            self.i += 1
            return "(?=[\\n\\r\\u2028\\u2029]|\\Z)" if self.multiline else "\\Z"
        if ch == "\\" and self.peek(1) in ("b", "B"):
            self.i += 2
            # Python's \b under re.ASCII uses [A-Za-z0-9_], as JS does.
            return "\\b" if self.p[self.i - 1] == "b" else "\\B"
        if self.p.startswith("(?=", self.i) or self.p.startswith("(?!", self.i):
            look = self.p[self.i:self.i + 3]
            self.i += 3
            inner = self.disjunction()
            self.expect(")")
            atom = look + inner + ")"
            # Annex B allows quantified lookaheads; Python does not.
            if self.peek() in ("*", "+", "?") or (self.peek() == "{" and self._quantifier_ahead()):
                raise UnsupportedJsRegex("quantified lookahead")
            return atom
        if self.p.startswith("(?<=", self.i) or self.p.startswith("(?<!", self.i):
            look = self.p[self.i:self.i + 4]
            self.i += 4
            inner = self.disjunction()
            self.expect(")")
            atom = look + inner + ")"
            try:
                re.compile(atom, re.ASCII)
            except re.error as error:
                raise UnsupportedJsRegex(f"lookbehind not fixed-width in Python: {error}")
            return atom
        if ch in ("*", "+", "?"):
            raise JsRegexSyntaxError("Nothing to repeat")
        if ch == "{" and self._quantifier_ahead():
            raise JsRegexSyntaxError("Nothing to repeat")
        atom = self.atom()
        return atom + self.quantifier()

    def expect(self, ch):
        if self.peek() != ch:
            raise JsRegexSyntaxError(f"expected {ch!r}")
        self.i += 1

    def _quantifier_ahead(self) -> bool:
        return re.match(r"\{[0-9]+(,[0-9]*)?\}", self.p[self.i:]) is not None

    def quantifier(self) -> str:
        ch = self.peek()
        q = ""
        if ch in ("*", "+", "?"):
            self.i += 1
            q = ch
        elif ch == "{":
            m = re.match(r"\{([0-9]+)(,([0-9]*))?\}", self.p[self.i:])
            if not m:
                return ""  # Annex B: a literal "{"; atom() handles it next.
            self.i += m.end()
            lo = int(m.group(1))
            if m.group(2) is None:
                q = "{%d}" % lo
            elif m.group(3) == "":
                q = "{%d,}" % lo
            else:
                hi = int(m.group(3))
                if hi < lo:
                    raise JsRegexSyntaxError("numbers out of order in {} quantifier")
                q = "{%d,%d}" % (lo, hi)
            if lo > 4294967294:
                raise UnsupportedJsRegex("repeat count beyond Python's limit")
        else:
            return ""
        if self.peek() == "?":
            self.i += 1
            q += "?"
        if self.peek() in ("*", "+", "?") or (self.peek() == "{" and self._quantifier_ahead()):
            raise JsRegexSyntaxError("Nothing to repeat")
        return q

    def atom(self) -> str:
        ch = self.peek()
        if ch == ".":
            self.i += 1
            return "[\\x00-\\uffff]" if self.dotall else _class(_complement(_JS_LINE_TERMINATORS))
        if ch == "(":
            return self.group()
        if ch == "[":
            return self.char_class()
        if ch == "\\":
            return self.atom_escape()
        if ch == "]" or ch == "}" or ch == "{":
            self.i += 1
            return re.escape(ch)
        self.i += 1
        return re.escape(ch)

    def group(self) -> str:
        if self.p.startswith("(?:", self.i):
            self.i += 3
            inner = self.disjunction()
            self.expect(")")
            return "(?:" + inner + ")"
        if self.p.startswith("(?<", self.i):
            m = re.match(r"\(\?<([A-Za-z_$][A-Za-z0-9_$]*)>", self.p[self.i:])
            if not m:
                raise UnsupportedJsRegex("capture group name outside ASCII identifiers")
            name = m.group(1)
            if "$" in name:
                raise UnsupportedJsRegex("'$' in group name")
            if name in self.group_names:
                raise JsRegexSyntaxError("Duplicate capture group name")
            self.group_names.append(name)
            self.i += m.end()
            self.group_count += 1
            inner = self.disjunction()
            self.expect(")")
            return "(?P<" + name + ">" + inner + ")"
        if self.p.startswith("(?", self.i):
            # Modifiers (?i:...) and anything else: V8 may or may not accept.
            raise UnsupportedJsRegex("group modifier or unknown group syntax")
        self.i += 1
        self.group_count += 1
        inner = self.disjunction()
        self.expect(")")
        return "(" + inner + ")"

    def _hex_escape(self, length) -> int | None:
        chunk = self.p[self.i:self.i + length]
        if len(chunk) == length and all(c in _HEX for c in chunk):
            self.i += length
            return int(chunk, 16)
        return None

    def _escape_code_unit(self, in_class: bool):
        """Consume an escape after the backslash. Returns ('ranges', list) or
        ('unit', int)."""
        ch = self.peek()
        if ch is None:
            raise JsRegexSyntaxError("\\ at end of pattern")
        self.i += 1
        if ch in _CLASS_ESCAPES:
            return ("ranges", _CLASS_ESCAPES[ch])
        if ch in _CONTROL_ESCAPES:
            return ("unit", _CONTROL_ESCAPES[ch])
        if ch == "b" and in_class:
            return ("unit", 0x08)
        if ch == "0" and not (self.peek() or "").isdigit():
            return ("unit", 0)
        if ch == "x":
            value = self._hex_escape(2)
            return ("unit", value if value is not None else ord("x"))
        if ch == "u":
            value = self._hex_escape(4)
            return ("unit", value if value is not None else ord("u"))
        if ch == "c":
            nxt = self.peek()
            if nxt is not None and nxt.isascii() and nxt.isalpha():
                self.i += 1
                return ("unit", ord(nxt) % 32)
            raise UnsupportedJsRegex("Annex B \\c without a letter")
        if ch.isdigit():
            raise UnsupportedJsRegex("backreference or legacy octal escape")
        if ch == "k":
            raise UnsupportedJsRegex("named backreference")
        # Identity escape (Annex B): the character itself, including \Z, \A.
        if ord(ch) > 0xFFFF:
            raise UnsupportedJsRegex("astral character in pattern")
        return ("unit", ord(ch))

    def atom_escape(self) -> str:
        self.i += 1  # backslash
        kind, value = self._escape_code_unit(in_class=False)
        if kind == "ranges":
            return _class(value)
        return _class([(value, value)])

    def char_class(self) -> str:
        self.i += 1  # [
        negate = False
        if self.peek() == "^":
            negate = True
            self.i += 1
        ranges: list[tuple[int, int]] = []

        def read_item():
            ch = self.peek()
            if ch is None:
                raise JsRegexSyntaxError("Unterminated character class")
            if ch == "\\":
                self.i += 1
                return self._escape_code_unit(in_class=True)
            self.i += 1
            if ord(ch) > 0xFFFF:
                raise UnsupportedJsRegex("astral character in pattern")
            return ("unit", ord(ch))

        while True:
            if self.peek() is None:
                raise JsRegexSyntaxError("Unterminated character class")
            if self.peek() == "]":
                self.i += 1
                break
            first = read_item()
            if self.peek() == "-" and self.peek(1) not in ("]", None):
                save = self.i
                self.i += 1
                second = read_item()
                if first[0] == "unit" and second[0] == "unit":
                    if second[1] < first[1]:
                        raise JsRegexSyntaxError("Range out of order in character class")
                    ranges.append((first[1], second[1]))
                    continue
                # Annex B: a class escape on either side makes "-" literal.
                for item in (first, ("unit", ord("-")), second):
                    if item[0] == "ranges":
                        ranges.extend(item[1])
                    else:
                        ranges.append((item[1], item[1]))
                del save
                continue
            if first[0] == "ranges":
                ranges.extend(first[1])
            else:
                ranges.append((first[1], first[1]))
        merged = _merge(ranges)
        return _class(_complement(merged) if negate else merged)


def _merge(ranges):
    out = []
    for lo, hi in sorted(ranges):
        if out and lo <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


@lru_cache(maxsize=256)
def compile_js_regex(pattern: str, flags: str = ""):
    """Compile a JS pattern to a Python regex over UTF-16 code units."""
    unknown = set(flags) - {"s", "m", "g", "y", "d"}
    if unknown:
        raise UnsupportedJsRegex(f"flags {''.join(sorted(unknown))}")
    if "y" in flags:
        raise UnsupportedJsRegex("sticky flag")
    if any(ord(ch) > 0xFFFF for ch in pattern):
        raise UnsupportedJsRegex("astral character in pattern")
    translated = _Translator(pattern, flags).translate()
    try:
        return re.compile(translated, re.ASCII)
    except re.error as error:  # translation produced something Python rejects
        raise UnsupportedJsRegex(f"python rejected translation: {error}") from None


def js_regex_test(pattern: str, subject: str, flags: str = "") -> bool:
    """``new RegExp(pattern, flags).test(subject)`` on a fresh RegExp.

    The platform builds a new RegExp per test, so the ``g`` flag's
    ``lastIndex`` state never carries over; ``search`` from index 0 is exact.
    """
    compiled = compile_js_regex(pattern, flags)
    return compiled.search(to_code_units(subject)) is not None
