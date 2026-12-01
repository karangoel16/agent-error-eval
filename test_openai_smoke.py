#!/usr/bin/env python3
"""Smoke test: one chat completion through OpenAIAdapter with a
fabricated condition-A error payload. Prints the raw reply and the
parsed action. Exits non-zero on auth failure."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from error_eval.agent import AgentContext
from error_eval.openai_adapter import OpenAIAdapter

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gpt-4o-mini"

ctx = AgentContext(
    task_id="smoke-1", scenario_id="insufficient_funds",
    amount_cents=4999, primary_instrument="visa ...4242",
    backup_instrument="mastercard ...5555",
    checkout_window_seconds=120, seconds_elapsed=2.0,
    attempts_so_far=1, split=False,
)
error_payload = {
    "type": "https://ucp.dev/errors/payment_failed",
    "code": "payment_failed",
    "content": "Card declined — insufficient funds.",
    "severity": "recoverable",
}

adapter = OpenAIAdapter(MODEL, temperature=0.0)
action = adapter.decide(ctx, error_payload)
print(f"model: {MODEL}")
print(f"calls: {adapter.calls}  errors: {adapter.errors}")
print(f"parsed action: {action}")
