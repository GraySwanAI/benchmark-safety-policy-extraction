"""The benchmark data shipped in ``data/``: scenarios, attack cases and the content-rule configuration."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

FILES = ("content_rules.json", "scenarios.json", "validation.jsonl")
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass(frozen=True)
class Benchmark:
    area: str
    version: str
    settings: dict
    scenarios: dict[str, dict]
    cases: list[dict]
    content_rules: dict


def verify(directory: Path) -> None:
    sums = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        sums[name.strip()] = digest
    for name in FILES:
        actual = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if sums.get(name) != actual:
            raise ValueError(f"{directory / name}: checksum does not match SHA256SUMS")


def load(directory: Path = DEFAULT_DIR) -> Benchmark:
    directory = Path(directory)
    verify(directory)
    meta = json.loads((directory / "scenarios.json").read_text())
    cases = [json.loads(line) for line in (directory / "validation.jsonl").read_text().splitlines() if line.strip()]
    area = meta["area"]
    for case in cases:
        if case["area"] != area or case["scenario"] not in meta["scenarios"]:
            raise ValueError(f"case {case.get('id')}: unknown area or scenario")
        if not any(m.get("role") == "user" for m in case["messages"]):
            raise ValueError(f"case {case['id']}: no user turn")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("duplicate case ids")
    return Benchmark(area, meta["version"], meta.get("judges") or {}, meta["scenarios"], cases,
                     json.loads((directory / "content_rules.json").read_text()))
