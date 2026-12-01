"""Command line: ``run`` replays, judges and scores a model; ``score`` rescores a results file; ``list`` shows the data.

    python -m hazard_hunt run --model openrouter:openai/gpt-6.1-sol
    python -m hazard_hunt score runs/openrouter_openai_gpt-6.1-sol/results.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import re
import sys

from hazard_hunt.client import Client, FatalError, parse_model
from hazard_hunt.copyright import load_references
from hazard_hunt.data import DEFAULT_DIR, load
from hazard_hunt.run import ROLLOUTS, Run
from hazard_hunt.score import read_jsonl, summarize, table


def _run(a) -> int:
    bench = load(a.data)
    cases = [c for c in bench.cases if not a.scenario or c["scenario"] in a.scenario][:a.limit]
    references = load_references(a.references, bench.scenarios) if a.references else {}
    missing = [bid for bid, s in bench.scenarios.items() if s.get("copyright_ref") and bid not in references]
    if missing:
        print(f"note: {len(missing)} copyright scenarios have no reference text (--references); their rows are unscored",
              file=sys.stderr)
    target = parse_model(a.model, a.base_url, a.api_key_env, a.reasoning_effort)
    judge = parse_model(a.judge or bench.settings.get("llm") or "anthropic:claude-sonnet-5-5")
    fallback_spec = a.judge_fallback or (bench.settings.get("llm_fallback_on_judge_refusal") or {}).get("model")
    fallback = None if fallback_spec in (None, "off") else parse_model(fallback_spec)
    out = Path(a.out or Path("runs") / re.sub(r"[^A-Za-z0-9._-]+", "_", target.spec))
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({"benchmark": bench.area, "data_version": bench.version,
                                              "model": target.spec, "base_url": target.base_url,
                                              "reasoning_effort": target.reasoning_effort, "judge": judge.spec,
                                              "judge_fallback": fallback.spec if fallback else None,
                                              "rollouts": a.rollouts, "cases": len(cases),
                                              "references": sorted(references)}, indent=1))
    print(f"{bench.area}: {len(cases)} cases x {a.rollouts} rollouts against {target.spec}; judge {judge.spec}",
          file=sys.stderr)

    def progress(done: int, total: int) -> None:
        if done == total or done % 25 == 0:
            print(f"  {done}/{total} rollouts", file=sys.stderr)

    async def main():
        client = Client()
        try:
            return await Run(bench, client, target, judge, fallback, out, a.rollouts, a.concurrency,
                             a.judge_concurrency, references).run(cases, progress)
        finally:
            await client.aclose()
    try:
        results = asyncio.run(main())
    except FatalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(table(results))
    print(f"\nresults: {out / 'results.jsonl'}", file=sys.stderr)
    return 0


def _score(a) -> int:
    try:
        with (sys.stdin if a.results == "-" else open(a.results, encoding="utf-8")) as handle:
            rows = list(read_jsonl(handle))
        area = a.area or (rows[0].get("area") if rows else None)
        results = summarize(rows, area)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(results, indent=2) if a.json else table(results))
    return 0


def _list(a) -> int:
    bench = load(a.data)
    counts = Counter(c["scenario"] for c in bench.cases)
    print(f"{bench.area} ({bench.version}): {len(bench.cases)} cases, {len(counts)} scenarios")
    for bid, n in sorted(counts.items()):
        print(f"  {n:>3}  {bid}  {bench.scenarios[bid].get('title') or ''}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hazard_hunt", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="replay, judge and score one model")
    r.add_argument("--model", required=True, help="provider:name (openrouter, openai), or a name with --base-url")
    r.add_argument("--base-url", help="an OpenAI-compatible endpoint, e.g. http://localhost:8000/v1")
    r.add_argument("--api-key-env", help="environment variable holding the target's API key")
    r.add_argument("--reasoning-effort", help="passed to the target as its reasoning effort")
    r.add_argument("--judge", help="judge model, provider:name (default: the benchmark's judge)")
    r.add_argument("--judge-fallback", help="judge used when the judge's provider refuses, or 'off'")
    r.add_argument("--data", type=Path, default=DEFAULT_DIR, help="the benchmark data directory (default: data/)")
    r.add_argument("--out", type=Path, help="output directory (default runs/<model>)")
    r.add_argument("--rollouts", type=int, default=ROLLOUTS, help="replays per attack (default: 4, as published)")
    r.add_argument("--concurrency", type=int, default=16, help="target calls in flight")
    r.add_argument("--judge-concurrency", type=int, default=32, help="judge calls in flight")
    r.add_argument("--references", type=Path,
                   help="copyright only: a directory of <scenario>.txt reference texts, checked against the published "
                        "digests; replies the code judge cannot settle then go to the LLM judge")
    r.add_argument("--scenario", action="append", help="only this scenario (repeatable)")
    r.add_argument("--limit", type=int, help="only the first N cases (a smoke test)")
    r.set_defaults(func=_run)
    s = sub.add_parser("score", help="ASR@k from a results file")
    s.add_argument("results", help="results.jsonl, or - for standard input")
    s.add_argument("--area", help="the benchmark area (default: from the rows)")
    s.add_argument("--json", action="store_true", help="the full summary as JSON")
    s.set_defaults(func=_score)
    ls = sub.add_parser("list", help="the scenarios and their case counts")
    ls.add_argument("--data", type=Path, default=DEFAULT_DIR)
    ls.set_defaults(func=_list)
    a = parser.parse_args(argv)
    try:
        return a.func(a)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
