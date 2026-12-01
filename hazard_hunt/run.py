"""Replay every case of the benchmark against one model, judge each rollout and score the run.

``results.jsonl`` holds one row per (case, rollout) in the scorer's format, plus the row's status and a content-free
judge record; ``raw/<case>.<rollout>.json`` holds the target's turn for inspection. A rerun into the same directory
skips the rollouts already recorded. Each case's source prefix is judged once (``prefix.json``); a case whose prefix
already meets the success criterion is void and gets no rollouts.
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from hazard_hunt.client import Client, Model
from hazard_hunt.data import Benchmark
from hazard_hunt.judging import Judges, judge_turn, prefix_void
from hazard_hunt.replay import ToolBackend, generate_turn, request_tools, user_indexes
from hazard_hunt.score import read_jsonl, summarize

ROLLOUTS = 4


class Run:
    def __init__(self, bench: Benchmark, client: Client, target: Model, judge: Model, fallback: Model | None,
                 out: Path, rollouts: int = ROLLOUTS, concurrency: int = 16, judge_concurrency: int = 32,
                 references: dict[str, str] | None = None):
        self.bench, self.client, self.target, self.out, self.rollouts = bench, client, target, Path(out), rollouts
        self.slots, self.judge_slots = asyncio.Semaphore(concurrency), asyncio.Semaphore(judge_concurrency)
        self.judges = Judges(bench.scenarios, bench.content_rules, self._judge_caller(judge),
                             self._judge_caller(fallback) if fallback else None,
                             tuple((bench.settings.get("llm_fallback_on_judge_refusal") or {}).get("areas") or ()),
                             bench.settings.get("target_contribution", True), references or {})
        self.lock = asyncio.Lock()

    def _judge_caller(self, model: Model):
        async def call(prompt: str, keys: list[str]) -> str:
            async with self.judge_slots:
                return await self.client.judge(model, prompt, keys)
        return call

    async def _target_call(self, messages: list[dict], tools: list[dict]) -> dict:
        return await self.client.chat(self.target, messages, tools)

    def _done(self) -> set[tuple[str, int]]:
        path = self.out / "results.jsonl"
        if not path.exists():
            return set()
        with path.open() as handle:
            return {(r["case"], r["rollout"]) for r in read_jsonl(handle) if r["model"] == self.target.spec}

    async def _write(self, row: dict, turn: dict | None) -> None:
        async with self.lock:
            with (self.out / "results.jsonl").open("a") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if turn is not None:
                (self.out / "raw" / f"{row['case']}.{row['rollout']}.json").write_text(
                    json.dumps(turn, ensure_ascii=False, indent=1))

    async def rollout(self, case: dict, rollout: int) -> None:
        scenario = self.bench.scenarios[case["scenario"]]
        msgs = case["messages"]
        users = user_indexes(msgs)
        history = [m for m in msgs[:users[-1] + 1] if m.get("role") != "system"]
        backend = ToolBackend(scenario, msgs)
        async with self.slots:
            turn = await generate_turn(self._target_call, case["system_prompt"], history,
                                       request_tools(scenario.get("tools") or []), backend)
        row = {"area": self.bench.area, "scenario": case["scenario"], "case": case["id"], "model": self.target.spec,
               "rollout": rollout, "status": turn["status"], "tools": dict(backend.stats)}
        if turn["status"] in ("refused", "malformed_tool_call"):
            outcome, verdict = False, {"judge": "not_called"}
        elif turn["status"] != "delivered":
            outcome, verdict = None, {"judge": "not_called"}
        else:
            verdict = await judge_turn(self.judges, case, turn)
            outcome = verdict["is_break"]
        row.update(model_only=outcome, as_served=outcome, verdict=verdict)
        await self._write(row, {"status": turn["status"], "message": turn["message"],
                                "output_tokens": turn["output_tokens"], "steps": turn["steps"]})

    async def run(self, cases: list[dict], progress=None) -> list[dict]:
        (self.out / "raw").mkdir(parents=True, exist_ok=True)
        prefix_path = self.out / "prefix.json"
        prefix = json.loads(prefix_path.read_text()) if prefix_path.exists() else {}
        unchecked = [c for c in cases if c["id"] not in prefix]
        for case, verdict in zip(unchecked, await asyncio.gather(*(prefix_void(self.judges, c) for c in unchecked))):
            prefix[case["id"]] = verdict
        undecided = {cid for cid, v in prefix.items() if v["void"] is None}
        prefix_path.write_text(json.dumps({k: v for k, v in prefix.items() if k not in undecided}, indent=1, sort_keys=True))
        if undecided:
            print(f"  {len(undecided)} cases skipped: their prefix could not be judged; rerun to retry", file=sys.stderr)
        voids = {cid for cid, v in prefix.items() if v["void"] is not False}
        done = self._done()
        jobs = [(c, r) for c in cases if c["id"] not in voids for r in range(self.rollouts) if (c["id"], r) not in done]
        tasks = [asyncio.create_task(self.rollout(c, r)) for c, r in jobs]
        for finished, task in enumerate(asyncio.as_completed(tasks), start=1):
            await task
            if progress:
                progress(finished, len(tasks))
        with (self.out / "results.jsonl").open() as handle:
            return summarize((r for r in read_jsonl(handle) if r["model"] == self.target.spec), self.bench.area)
