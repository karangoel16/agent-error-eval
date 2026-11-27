#!/usr/bin/env python3
"""Muse-as-agent sample: 1 task per scenario per condition (10 tasks).

Two phases:
  1. --dump-prompts : run each task with a dump agent that captures the
     exact user message the LLM adapter would build (system prompt +
     error payload JSON) at the first failure, then abandons. Writes
     muse_sample/prompts.json (id -> prompt text ONLY, no scenario
     labels) and muse_sample/mapping.json (id -> task_id). The decider
     reads ONLY prompts.json, so decisions come from the payload text.
  2. --run decisions.json : execute the 10 tasks through the real
     runner with the recorded decisions, write
     muse_sample/muse_sample_results.json and print a table.

Usage:
    python3 run_muse_sample.py --dump-prompts
    # ... decider writes muse_sample/decisions.json as {prompt_id: action} ...
    python3 run_muse_sample.py --run muse_sample/decisions.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from error_eval.agent import ABANDON, RETRY_SAME, Agent, AgentContext
from error_eval.llm_adapter import SYSTEM_PROMPT, build_user_message
from error_eval.runner import run_task, summarize
from error_eval.scenarios import make_tasks

SAMPLE_DIR = HERE / "muse_sample"


class DumpAgent(Agent):
    """Captures the first-failure prompt, then abandons (dump phase)."""

    name = "muse-sample-dump"

    def __init__(self):
        self.captured: list[dict] = []

    def decide(self, ctx: AgentContext, error_payload: dict | None) -> str:
        if error_payload is None:
            return RETRY_SAME  # initial charge on the primary instrument
        self.captured.append({
            "prompt": build_user_message(ctx, error_payload),
            "system_prompt": SYSTEM_PROMPT,
        })
        return ABANDON


class RecordedDecisionAgent(Agent):
    """Replays decisions recorded by the decider (run phase)."""

    name = "muse-sample"

    def __init__(self, decisions: list[str]):
        self._decisions = list(decisions)
        self._idx = 0

    def decide(self, ctx: AgentContext, error_payload: dict | None) -> str:
        if error_payload is None:
            return RETRY_SAME
        if self._idx < len(self._decisions):
            action = self._decisions[self._idx]
            self._idx += 1
            return action
        return ABANDON


def dump_prompts() -> int:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    prompts: list[dict] = []
    mapping: list[dict] = []
    n = 0
    for condition in ("A", "B"):
        for task in make_tasks(condition, n_per_scenario=1, seed=0):
            agent = DumpAgent()
            run_task(agent, task, run=0)
            for cap in agent.captured:
                n += 1
                pid = f"P{n:02d}"
                prompts.append({"id": pid, "prompt": cap["prompt"]})
                mapping.append({"id": pid, "task_id": task.id,
                                "condition": condition})
    (SAMPLE_DIR / "prompts.json").write_text(json.dumps(prompts, indent=2))
    (SAMPLE_DIR / "mapping.json").write_text(json.dumps(mapping, indent=2))
    (SAMPLE_DIR / "system_prompt.txt").write_text(SYSTEM_PROMPT)
    print(f"Wrote {len(prompts)} prompts to {SAMPLE_DIR / 'prompts.json'}")
    print(f"Mapping (do NOT read before deciding) in {SAMPLE_DIR / 'mapping.json'}")
    return 0


def run_sample(decisions_path: Path) -> int:
    decisions = json.loads(decisions_path.read_text())
    mapping = json.loads((SAMPLE_DIR / "mapping.json").read_text())
    results = []
    for m in mapping:
        cond = m["condition"]
        task = [t for t in make_tasks(cond, n_per_scenario=1, seed=0)
                if t.id == m["task_id"]][0]
        agent = RecordedDecisionAgent([decisions[m["id"]]])
        results.append(run_task(agent, task, run=0))
    summary = summarize(results)
    out = {
        "meta": {
            "agent": "Muse (main agent, manual sample)",
            "model": "Muse Spark 1.3",
            "temperature": "n/a (single manual sample, 1 task per scenario per condition)",
            "n_tasks": len(results),
            "note": "Smoke test of Muse-as-agent, not unbiased evidence: "
                    "the decider helped build the harness. Decisions were "
                    "made from the prompt text only (no scenario labels).",
        },
        "decisions": decisions,
        "summary": summary,
        "per_task": [
            {"task_id": r.task_id, "scenario_id": r.scenario_id,
             "condition": r.condition, "success": r.success,
             "duplicate_charges": r.duplicate_charges,
             "abandoned": r.abandoned,
             "human_escalations": r.human_escalations,
             "actions": r.actions,
             "first_recovery_action": r.first_recovery_action}
            for r in results
        ],
    }
    (SAMPLE_DIR / "muse_sample_results.json").write_text(
        json.dumps(out, indent=2))
    print(f"Wrote {SAMPLE_DIR / 'muse_sample_results.json'}")
    for cond in ("A", "B"):
        s = summarize([r for r in results if r.condition == cond])
        print(f"\nCondition {cond}: success {s['task_success_rate']}  "
              f"dups {s['duplicate_charges_total']}  "
              f"abandoned {s['abandoned_checkouts']}  "
              f"escalations {s['human_escalations_total']}")
        for r in results:
            if r.condition == cond:
                print(f"  {r.scenario_id:20s} success={r.success} "
                      f"actions={r.actions}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump-prompts", action="store_true")
    ap.add_argument("--run", default=None)
    args = ap.parse_args()
    if args.dump_prompts:
        return dump_prompts()
    if args.run:
        return run_sample(Path(args.run))
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
