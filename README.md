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
  - **C — per-leg state:** B plus machine-readable `fault_scope` on
    split payments only (leg 1 captured / leg 2 failed, amounts
    per-task, never fixed). Run with `run_llm.py --conditions C`.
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

LLM evaluation (needs an OpenAI-compatible key; the bundled adapter
uses the author's local credential helper — see
`error_eval/openai_adapter.py` — and external users should wire their
own key through the `LLMAgentAdapter` interface below):

```bash
python3 run_llm.py --model gpt-4o-mini --temperature 0 --runs 5 --seed 0
python3 run_llm.py --model gpt-4o-mini --temperature 0 --runs 1 --conditions C \
    --out error_eval/results/llm_gpt-4o-mini_faultscope_r1_results.json
python3 probe_faultscope.py    # why the model ignores fault_scope + variant trials
python3 probe_merge_fields.py  # two fields vs one merged field
python3 probe_clean_minimal.py # minimal do_not_retry + next_step only
```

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

## LLM evaluation results (gpt-4o-mini, temperature 0)

Five scenarios × 20 tasks per condition, 5 independent runs each
(`error_eval/results/llm_gpt-4o-mini_results.json`); condition C is a
single run (`llm_gpt-4o-mini_faultscope_r1_results.json`).

| Metric | A | B | C (1 run) |
|---|---|---|---|
| pass@1 / pass@5 | 0.75 / 0.68 | 0.74 / 0.69 | 0.72 / 0.72 |
| Duplicate charges | 50 | 51 | 65 |
| Human escalations | 20 | 20 | 20 |
| Wasted authorizations | 17 | 12 | 8 |
| Mean retries to success | 1.28 | 1.14 | 1.15 |

What moved and what didn't: structured errors did **not** change
success, duplicates, or escalations — the A/B gap is within noise
(McNemar p=1.0). The only consistent edges were narrower: wasted
authorizations 17 → 12, retries to success 1.28 → 1.14. The model
never checked state in either condition (0/100 tasks): on a timeout it
re-charged 20/20 times — retrying the same instrument without the hint,
switching to the backup with it. The hint changed the action, not the
outcome.

Condition C (per-leg state) also changed nothing on the split tasks:
the model still switched instruments 20/20 and never retried the failed
leg. The follow-up probes (`probe_*.py`, results in
`error_eval/results/probe_*.json`) isolate why:

- State as prose: check state 0/3. The model read the leg states
  accurately but didn't act on them — it believed it already knew the
  state and the closing window made a lookup feel like a delay.
- Prescriptive instruction ("MUST read checkout state before any new
  charge"): check state 6/6 across the two next_step arms.
- Minimal payload (`do_not_retry` + `next_step` only, no fault_scope,
  no idempotency state): check state 6/6. The hint-only control
  switched instruments 3/3 — the model reads `do_not_retry` as "don't
  retry the same instrument" and treats switching as compliant.
- Two fields vs one merged field: check state 3/3 in both arms — no
  behavioral difference; the model preferred the separation on clarity.

Conclusion: a hint says what not to do, state says what happened, and
neither compels the safe action. The behavior has to arrive in-band, in
the payload, as an instruction. That is the `next_step` proposal
(UCP #1179): `retry_hint: do_not_retry` plus a prescriptive `next_step`,
as two separate fields.

## Limitations

- Simulated provider: it does **not** dedupe same-key retries, so a
  same-key re-attempt that a real provider would dedupe still lands as
  a second charge here (worst case for duplicates).
- `charged: false` in the condition-B idempotency state is scoped to
  the leg-2 key while leg 1 is captured — the field's scope is ambiguous.
- One model so far (gpt-4o-mini, temperature 0); results will vary by model.
- The scripted pilot is mechanics validation only — never cite its
  numbers as evidence for the hypothesis.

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

**Done:** the real LLM evaluation for one model (gpt-4o-mini, temp 0):
5-run A/B, 1-run condition C, and the three probes. Results are in
`error_eval/results/` and summarized above.

**Still to do:** repeat on at least one more model, since results will
vary by model; publish this repo and link it from UCP #1179.

**For the paper update:** Section 6 says the evaluation is "designed,
not yet run." Once the LLM evaluation exists, replace that framing with
the measured numbers, add the threats-to-validity discussion the results
support (simulated provider, one protocol, modeled fees), and cite the
harness repo. Do not update the paper from the rule-based pilot — its
numbers are a mechanics check, not a finding.

## Layout

```
run_pilot.py                 # pilot entry point (rule-based agent)
run_llm.py                   # LLM evaluation entry point (OpenAI model)
probe_faultscope.py          # why the model ignores fault_scope + variants
probe_merge_fields.py        # two fields vs one merged field
probe_clean_minimal.py       # minimal do_not_retry + next_step only
error_eval/
  provider.py                # simulated payment provider + ledger
  errors.py                  # condition A vs B error payloads (+ fault_scope for C)
  scenarios.py               # five Table 2 scenarios + task generation
  agent.py                   # pluggable Agent interface + rule-based pilot agent
  llm_adapter.py             # OpenAI-compatible adapter (stubbed)
  openai_adapter.py          # OpenAI chat-completions adapter (local credential helper)
  runner.py                  # task execution, metrics, pass@1/pass@5
  results/                   # pilot + LLM + probe outputs (JSON)
tests/
  test_harness.py            # smoke tests incl. duplicate + A-vs-B controls
```
