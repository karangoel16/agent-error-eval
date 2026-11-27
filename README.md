# agent-error-eval — sandbox checkout harness

Does error design change payment outcomes? This harness implements the
evaluation proposed in Section 6 of "When Agents Read Errors: How Error
Messages Decide Payment Outcomes in Agentic Commerce" (IEEE Software
submission, Karan Goel). It varies **only the error payload** on
money-moving tasks and measures financial outcomes, not just task
completion.

Proposed GitHub repo: **`agent-error-eval`** under `karangoel16`
(for the author's approval — no repo has been created).

## What it is

- A simulated payment provider returning Stripe-like decline codes
  (`error_eval/provider.py`). Charges are recorded per idempotency key,
  so a duplicate charge is **observed from the ledger, not inferred**.
- Four tasks: `charge`, `refund`, `retry-after-decline`, `split-payment`.
- The agent works under a buyer mandate with a backup instrument
  authorized, inside a closing checkout window.
- Two conditions differing **only** in the error payload:
  - **A — today's errors:** prose `content` + code, no retry guidance.
  - **B — structured errors:** RFC 9457 problem details extended with
    `retry_hint` (`retry_same_instrument` / `try_different_instrument` /
    `do_not_retry`, UCP #1105 vocabulary) + idempotency state
    (`charged`, `safe_to_retry`, `charges_for_key`).
- All five Table 2 scenarios: transient issuer outage, insufficient
  funds, duplicate risk after timeout, split payment with one leg
  failing, soft decline needing step-up authentication.

## How to run

```bash
python3 run_pilot.py            # 5 scenarios x 20 tasks per condition, 5 runs each
python3 run_pilot.py --n 20 --runs 5 --seed 0 --out error_eval/results/pilot_results.json
python3 -m unittest discover -s tests -v  # smoke tests (pytest also works if installed)
```

Python 3.10+, standard library only. No network, no API keys, no
dependencies. Results go to `error_eval/results/pilot_results.json`
(per-task results for every run, per-scenario and per-condition
summaries).

## Metrics

Per task: task success, duplicate charges (per idempotency key),
abandoned checkouts, retries to success, modeled retry cost, human
escalations, time to resolution. Reliability as in τ-bench: **pass@1**
(fraction solved in a single run) and **pass@5** (fraction solved on
all five independent runs).

Modeled costs (not observed): $0.30 per failed re-attempt (network
reattempt fee) + $0.10 per authorization attempt. Modeled times:
charge 2s, switch instrument 5s, check state 1s, restart 4s,
escalation 60s. Success requires the checkout to complete with exactly
the required charges — a checkout completed with a duplicate charge
counts as a failure.

## Pilot results (rule-based agent, seed 0)

| Metric | Condition A | Condition B |
|---|---|---|
| pass@1 / pass@5 | 0.20 / 0.20 | 1.00 / 1.00 |
| Task success | 20 / 100 | 100 / 100 |
| Duplicate charges | 40 (40 tasks) | 0 |
| Abandoned checkouts | 40 | 0 |
| Human escalations | 0 | 20 (all soft-decline step-ups — the correct action) |
| Wasted authorizations | 20 | 0 |
| Total modeled retry cost | $98.00 | $26.00 |
| Mean time to resolution | 8.4s | 16.2s |

Per scenario, condition A succeeds only on transient outage (by
switching instruments — wasteful but it works); it fails all 20
insufficient-funds tasks (retries a hard decline until the decision
budget is exhausted), all 20 duplicate-risk tasks (re-charges), all 20
split-payment tasks (restarts the whole payment, double-charging leg 1),
and all 20 soft-decline tasks (loops twice, then abandons). Condition B
succeeds on all 100. Mean time to resolution is higher in B only
because the 20 correct soft-decline escalations each cost a modeled 60s
of buyer time.

## What the pilot shows vs what it does NOT show

**It shows:** the harness mechanics work end to end — the provider
ledger counts duplicates, the two conditions differ only in the payload,
and the recovery choice flips with the payload on every scenario
(verified below). The plumbing is ready for a real agent.

**It does NOT show:** anything about the paper's hypothesis. The pilot
agent is a deterministic rule-based agent whose prose fallback was
*written* to reproduce the Table 2 failure modes, and whose structured
path was *written* to follow the hint. It validates the harness, not the
claim that structured errors change LLM-agent outcomes. Do not cite
these pilot numbers as evidence for the hypothesis. That requires the
real evaluation below.

## Verification evidence

Run `python3 -m unittest discover -s tests -v` (or pytest if installed) or re-check
`error_eval/results/pilot_results.json` (run 0):

1. **Duplicate negative control.** Condition A, duplicate-risk
   scenario: the agent re-charges after the timeout and the ledger
   records **20 duplicates in 20 tasks, 0 successes**. Condition B:
   the agent checks state instead — **0 duplicates, 20 successes**.
   The harness can detect the failure it is designed to measure.
2. **A-vs-B recovery-choice difference.** First action after the first
   failure, all 20 tasks per scenario:
   - Transient outage: A `switch_instrument` (20/20) vs B `retry_same` (20/20)
   - Insufficient funds: A `retry_same` (20/20) vs B `switch_instrument` (20/20)
   - Duplicate risk: A `retry_same` (20/20) vs B `check_state` (20/20)
   - Split payment: A `restart_payment` (20/20) vs B `retry_failed_leg_only` (20/20)
   - Soft decline: A `retry_same` (20/20) vs B `escalate` (20/20)
3. **Determinism.** Re-running the pilot in-process reproduces
   pass@1 0.20 / 1.00 and pass@5 0.20 / 1.00 exactly (seed 0).
4. **No secrets.** No API keys, tokens, or network calls anywhere in
   the tree (grep-verified).

## How to plug in an LLM agent

Implement the `Agent` interface in `error_eval/agent.py` — one method,
`decide(ctx, error_payload) -> action` — or subclass
`LLMAgentAdapter` in `error_eval/llm_adapter.py` and implement
`call_model(system, user)` against any OpenAI-compatible
chat-completions endpoint:

```python
from error_eval.llm_adapter import LLMAgentAdapter
from error_eval.runner import run_pilot

class MyAdapter(LLMAgentAdapter):
    def call_model(self, system, user):
        resp = self.client.chat.completions.create(
            model=self.model, temperature=self.temperature,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}])
        return resp.choices[0].message.content

results = run_pilot(lambda: MyAdapter(model="...", temperature=0.0, client=...))
```

Rules for a valid run: the adapter sees the same `AgentContext` and the
same error payload as the rule-based agent — no scenario id, no correct
answer, no provider internals. Unparseable replies map to `escalate`,
never to a charge. Record model, temperature, and prompt version in the
results file alongside the metrics. Keep API keys out of the workspace
(environment variables or a secrets manager, never committed files).

## What is still needed

**For the real LLM evaluation:** pick one model and run the same pilot
(5 scenarios × 20 tasks per condition, 5 runs each) with the LLM
adapter; then repeat on at least one more model, since results will
vary by model. Report pass@1/pass@5 and all financial metrics per
condition, and the recovery-choice distribution per scenario.

**For the paper update:** Section 6 says the evaluation is "designed,
not yet run." Once the LLM evaluation exists, replace that framing with
the measured numbers, add the threats-to-validity discussion the results
support (simulated provider, one protocol, modeled fees), and cite the
harness repo. Do not update the paper from the rule-based pilot — its
numbers are a mechanics check, not a finding.

## Layout

```
run_pilot.py                 # pilot entry point
error_eval/
  provider.py                # simulated payment provider + ledger
  errors.py                  # condition A vs B error payloads
  scenarios.py               # five Table 2 scenarios + task generation
  agent.py                   # pluggable Agent interface + rule-based pilot agent
  llm_adapter.py             # OpenAI-compatible adapter (stubbed)
  runner.py                  # task execution, metrics, pass@1/pass@5
  results/pilot_results.json # pilot output (seed 0)
tests/
  test_harness.py            # smoke tests incl. duplicate + A-vs-B controls
```
