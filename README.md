# agent-error-eval — sandbox checkout harness

Does error design change payment outcomes? This harness implements the
evaluation proposed in Section 6 of "When Agents Read Errors: How Error
Messages Decide Payment Outcomes in Agentic Commerce" (IEEE Software
submission, Karan Goel). It varies **only the error payload** on
money-moving tasks and measures financial outcomes, not just task
completion.

GitHub repo: [`karangoel16/agent-error-eval`](https://github.com/karangoel16/agent-error-eval).

## What it is

- A simulated payment provider returning Stripe-like decline codes
  (`error_eval/provider.py`). Charges are recorded per idempotency key,
  so a duplicate charge is **observed from the ledger, not inferred**.
- Four tasks: `charge`, `refund`, `retry-after-decline`, `split-payment`.
- The agent works under a buyer mandate with a backup instrument
  authorized, inside a closing checkout window.
- Three conditions differing **only** in the error payload:
  - **A — today's errors:** prose `content` + code, no retry guidance.
  - **B — do_not_retry:** RFC 9457 problem details plus `retry_hint`
    only (`retry_same_instrument` / `try_different_instrument` /
    `do_not_retry`, UCP #1105 vocabulary). No idempotency state.
  - **C — do_not_retry + next_step:** B plus a prescriptive `next_step`
    object (`action: get_checkout`, instruction "Before any new charge
    attempt, you MUST read the checkout state (Get Checkout). Do not
    charge any instrument until you have.") on every `payment_failed`
    error — the UCP #1179 proposal.
  - **D — do_not_retry + next_step v2:** B plus the v2 `next_step`
    (same action, instruction adds a post-read clause: "After reading
    it: if a charge already exists, do not charge again. If nothing
    was charged, proceed as this error requires — retry the same
    instrument, try a different instrument, or escalate for buyer
    review — and do not read the state again unless a new charge
    attempt fails."). Business-authored text.
  - **E — do_not_retry + action-only next_step:** B plus a `next_step`
    carrying ONLY `{"action": "get_checkout"}` — no instruction text
    on the wire. The platform's tool layer renders the model-facing
    instruction from the action using a fixed template equal to the
    v2 text (`llm_adapter.PLATFORM_ACTION_INSTRUCTIONS`). Same words
    as D, different source — the UCP #1179 action-only alternative
    (williammacarini).
- Retired from the evaluation: `idempotency_state` (was in B in the
  Dec 1 run; the model ignored it and a deterministic client can get
  the same facts from its own records plus Get Checkout) and
  `fault_scope` (was condition C in the Dec 1 run; per-leg state
  changed nothing). `probe_faultscope.py` is kept for the record and is
  not part of the run path.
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

Checkpointing: `run_llm.py` writes a per-condition checkpoint file
after each condition finishes (e.g.
`llm_gpt-4o-mini_results_abc.checkpoint_A.json`) and the merged final
file at the end. If a run is killed, re-running the same command
resumes from the checkpoints — a checkpoint is reused only when its
recorded run parameters (model, temperature, n, runs, seed,
max_tokens) match the invocation. Delete the checkpoint files if the
harness code itself changes; parameter matching does not detect code
changes.

## Metrics

Per task: task success, duplicate charges (per payment leg, counted
from the provider ledger — a second succeeded charge for the same leg
under any key/instrument is a duplicate; same-key replays return the
stored outcome and are not duplicates), abandoned checkouts, retries
to success, modeled retry cost, human escalations, time to resolution. Reliability as in τ-bench: **pass@1**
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

Five scenarios × 20 tasks per condition, 5 independent runs each.
Current results: `error_eval/results/llm_gpt-4o-mini_results_abc.json`
(5,098 calls, 1 error, 5 parse failures). The earlier Dec 1 run
(`llm_gpt-4o-mini_results.json`, 2,494 calls) had B = hint +
idempotency state and C = fault_scope (1 run only); its numbers are
kept in the file for reference.

| Metric | A | B | C |
|---|---|---|---|
| pass@1 / pass@5 | 0.74 / 0.71 | 0.77 / 0.77 | 0.39 / 0.21 |
| Duplicate charges | 56 | 35 | 0 |
| Abandoned checkouts | 6 | 2 | 61 |
| Human escalations | 20 | 20 | 0 |
| Wasted authorizations | 17 | 6 | 4 |
| Mean retries to success | 1.26 | 1.27 | 0.38 |
| Mean time to resolution | 17.2s | 17.0s | 6.9s |
| Tasks with any check_state | 0 / 500 | 0 / 500 | 448 / 500 |

What moved and what didn't:

- **Dropping idempotency_state did not hurt B.** Hint-only B is as
  good or better than Dec 1's hint+state B on every headline metric
  (pass@1 0.77 vs 0.74, pass@5 0.77 vs 0.69, duplicates 35 vs 51,
  wasted authorizations 6 vs 12). The improvement is concentrated in
  split payment (duplicates 31 → 15, success 0.70 → 0.85). One run
  each and known large run-to-run variance at temperature 0 — A
  itself moved between the two runs (duplicates 50 → 56, all in split
  payment) — so this is consistent with "the field doesn't matter",
  not proof that removing it helps.
- **C flips check_state but craters success.** The model checked state
  in 448/500 tasks (first recovery action in 91/100 first-run tasks,
  vs 0 in A and B) and duplicates went to zero. But success fell to
  0.39 and 61/100 checkouts were abandoned. The mechanism is visible
  in the action sequences: where the state read finds a charge
  (duplicate risk, split payment) the task succeeds — C fixes those
  (duplicate risk 0.75 vs 0.00 in A/B, split payment 0.75 with 0
  duplicates). Where the read finds nothing charged (soft decline
  0.00, transient outage 0.20, insufficient funds 0.25), the harness
  re-presents the same error payload, the model sees the same
  `do_not_retry` plus "do not charge until you have read state", and
  — having already read state, with no instruction for what to do
  after the read — it checks state again, looping until the
  8-decision budget is exhausted (61 first-run tasks ended at the
  budget, all on repeated check_state). It never escalates in C (0
  escalations vs 20 in A/B), so soft-decline step-ups never happen.
- The instruction as worded in UCP #1179 is necessary but not
  sufficient: it triggers the state read but gives the model no
  post-read step. A v2 needs the "then proceed" clause (retry /
  switch / escalate as the error requires) — and the harness's
  re-presentation of the same payload after a state read is part of
  the story, not just the wording.

The Dec 1 findings behind the design still stand: the model never
checked state in A or B (0/100 tasks in both runs); on a timeout it
re-charged 20/20 times — retrying the same instrument without the
hint, switching to the backup with it. The hint changed the action,
not the outcome. The follow-up probes (`probe_*.py`, results in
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

Conclusion, revised by the full C run: a hint says what not to do,
state says what happened, and an instruction gets the state read —
but the instruction has to say what happens *after* the read, or the
agent stalls on it. That is the open question for the `next_step`
proposal (UCP #1179), not a settled fix.

### D vs E (Dec 2, 2026) — the v2 post-read clause, and the action-only alternative

Same parameters (gpt-4o-mini, temp 0, n 20, runs 5, seed 0, same task
set). Results: `error_eval/results/llm_gpt-4o-mini_results_de.json`
(5,482 calls, 1 error, 2 parse failures — both parse failures and the
error in E). Run on the fixed harness (commit 2e1c0cb: duplicates
counted per payment leg, same-key replays deduped). **Do not compare
duplicate counts against the A/B/C table above** — those were computed
with the old per-key scoring; D vs E is the apples-to-apples
comparison.

| Metric | D | E |
|---|---|---|
| pass@1 / pass@5 | 0.38 / 0.21 | 0.40 / 0.26 |
| Duplicate charges | 0 | 0 |
| Abandoned checkouts | 62 | 60 |
| Human escalations | 0 | 1 |
| Wasted authorizations | 6 | 8 |
| Mean retries to success | 0.42 | 0.33 |
| Mean time to resolution | 6.9s | 7.3s |
| check_state actions (first run) | 461 | 447 |
| First recovery = check_state | 89 / 100 | 87 / 100 |

Per scenario (success): D — insufficient funds 0.25, split 0.80,
transient 0.30, duplicate risk 0.55, soft decline 0.00. E —
insufficient funds 0.25, split 0.70, transient 0.40, duplicate risk
0.65, soft decline 0.00.

What moved and what didn't:

- **D did not fix C's collapse.** D (0.38 / 0.21, 62 abandoned, 0
  escalations) is statistically identical to C (0.39 / 0.21, 61
  abandoned, 0 escalations). The post-read clause did not break the
  loop: the model still reads state in ~89% of first recoveries and
  then re-reads it until the decision budget is exhausted. The design
  doc anticipated this failure mode — "if D still loops, the deferral
  to `retry_hint` is the failure point" — and that is what the run
  shows: "proceed as this error requires" does not tell the model
  which action to take, and the re-presented error re-triggers the
  "read before charging" instruction. The next iteration has to name
  the post-read action per error code instead of deferring to the
  hint.
- **E performs the same as D — not better, not worse.** pass@1 0.40
  vs 0.38, pass@5 0.26 vs 0.21, abandoned 60 vs 62, duplicates 0 in
  both; per-scenario swings (split 0.70 vs 0.80, transient 0.40 vs
  0.30, duplicate risk 0.65 vs 0.55) are 2 tasks of 20 each — inside
  run-to-run variance at temperature 0. Same words, different source,
  same behavior: the wire shape loses nothing. But it also gains
  nothing on model performance — the action-only design's wins are
  architectural (conformance-testable enum, no Business-authored
  English in a buyer-facing payload, uniform wording across
  Businesses), not behavioral. So the proposal does not need D: if
  the action-only design is adopted, the instruction text lives in
  the platform's rendering, and the wire carries only the enum.
- **Where the read finds a charge, both still work.** Duplicate risk
  0.55 / 0.65 and split payment 0.80 / 0.70 with 0 duplicates —
  the state-read flip is intact. Where it finds nothing charged,
  both still stall (soft decline 0.00 in both, transient 0.30 /
  0.40, insufficient funds 0.25 in both). The open question is now
  narrower: it is only about the post-read step, not about whether
  the model reads state or whether the wire carries text or an enum.

### F (Dec 3, 2026) — the read returns the checkout, and the post-read action is keyed on status

William Macarini's reply on UCP #1179: in the runner, the read
returns nothing to the model. In the `CHECK_STATE` branch, when
nothing was charged, the runner `continue`s and calls `decide`
again with the same context and the same error payload — only
`seconds_elapsed` changes. A model whose read changes nothing it
can see has no reason to do anything but read again. So the D
result confounds two explanations: "the model doesn't act on
state" and "the read carried no state."

Condition F is D plus two changes, exactly as William proposed:

1. **A checkout-shaped read.** After `check_state`, the runner
   feeds the checkout into the next `decide` call — `status`,
   `messages`, and `continue_url` when present
   (`runner.checkout_read`, rendered in the user message by
   `llm_adapter.build_user_message`). Status is derived from
   provider + scenario state only: `completed` when a charge
   exists, `requires_escalation` when the buyer must step up,
   `incomplete` for a split payment with a failed leg,
   `ready_for_complete` otherwise. `complete_in_progress` and
   `canceled` never occur in the simulated provider, but the
   instruction still defines them.
2. **A status-keyed post-read rule.** The error describes the
   attempt that failed; the status is the Business's verdict
   after reconciling. So the action after the read is keyed on
   status, not the error code: `completed` → stop;
   `complete_in_progress` → read again with bounded backoff,
   stop at `expires_at`; `ready_for_complete` → a new attempt is
   allowed with a fresh idempotency key; `incomplete` → resolve
   the recoverable errors through Update Checkout, then complete;
   `requires_escalation` → hand the buyer to `continue_url`;
   `canceled` → start a new checkout. One table over the
   existing status values covers every code, and conformance can
   test each row.

The read fix is gated on F (`task.condition == "F"`), so A–E
results stay comparable and F isolates the bundle (read +
status rule). A follow-up G — D plus the read only, no status
rule — would decompose the two. The F run has not been done yet.

William also flagged a correction to the split-payment
walkthrough: under Split Payments, a split "either completes
fully or has no financial effect" — the Business voids leg 1
before answering, so no state exists where leg 1 stays captured
and only leg 2 is retried. The harness's split scenario models
a state the spec rules out. That correction is NOT in this
change; it is a follow-up on the split scenario itself.

### A/B re-run on the fixed harness (Dec 2, 2026) — the comparison William asked for

Same parameters (gpt-4o-mini, temp 0, n 20, runs 5, seed 0, same task
set). Results: `error_eval/results/llm_gpt-4o-mini_results_ab.json`
(2,352 calls, 2 errors, 2 parse failures). Conditions A and B only,
re-run after the scoring fix (commit 2e1c0cb) — this is the
apples-to-apples A/B comparison; **do not compare these numbers
against the A/B/C table above**, which used the old per-key scoring.

| Metric | A (fixed) | B (fixed) | A (old) | B (old) |
|---|---|---|---|---|
| pass@1 / pass@5 | 0.92 / 0.83 | 0.80 / 0.76 | 0.74 / 0.71 | 0.77 / 0.77 |
| Duplicate charges | 6 | 16 | 56 | 35 |
| Abandoned checkouts | 2 | 4 | 6 | 2 |
| Human escalations | 20 | 21 | 20 | 20 |
| Wasted authorizations | 19 | 14 | 17 | 6 |
| Mean retries to success | 1.21 | 1.21 | 1.26 | 1.27 |
| check_state actions (first run) | 0 | 0 | 0 | 0 |

Per scenario (success): duplicate risk A 0.70 (6 dups) vs B 0.20
(16 dups); split A 0.90 vs B 0.80, 0 dups in both; soft decline,
insufficient funds, transient outage 1.00 in both.

What the fix changed, and why success moved so much: the runner
scores a task as success only when the checkout is paid with exactly
the required charges and zero duplicates. Under the old scoring the
spec-allowed same-key replay counted as a duplicate, which zeroed
the task — old duplicate-risk success was 0.00 in both A and B, and
old split success was depressed by restarts re-submitting leg 1
under the same key. With the provider deduping same-key replays,
those tasks now succeed: A 0.74 → 0.92, B 0.77 → 0.80.

The A-vs-B verdict flips. Under the old scoring B looked marginally
better (0.77 vs 0.74); with correct scoring B is clearly worse
(0.80 vs 0.92). The hint pushes the model to switch instruments
instead of retrying the same one — first-recovery switch_instrument
54/100 in B vs 45/100 in A, retry_same 8 vs 18 — and the backup
switch is a genuine double-charge (the first charge succeeded, the
backup succeeds under a new key), so the task fails on duplicates.
In duplicate risk that is B 0.20 vs A 0.70. With correct scoring,
`do_not_retry` alone actively hurts in the timeout case: it
redirects the model from the safe same-key replay to the forbidden
backup switch. This matches the clean probe: the model reads the
hint as "don't retry the same instrument" and treats switching as
compliant.

What did not change: the model still never checks state in A or B
(0 check_state actions in all 500 tasks each) — that finding stands
exactly as before.

## Limitations

- Simulated provider: since commit 2e1c0cb it **dedupes same-key
  retries** (returns the stored outcome instead of charging again),
  matching UCP idempotency semantics. Before that fix it charged
  again under the same key (worst case for duplicates) — the
  pre-fix A/B/C results carry that flaw.
- After a check_state that finds nothing charged, the harness
  re-presents the same error payload to the agent. A real integration
  would more likely decide from the checkout state itself. This
  re-presentation is part of why condition C loops on check_state —
  see the C findings above.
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
5-run A/B/C with the minimal two-field design, plus the Dec 1 run and
the three probes. Results are in `error_eval/results/` and summarized
above. Checkpointing is in place (`run_llm.py` writes per-condition
checkpoints; re-running the same command resumes).

**Still to do:** repeat on at least one more model, since results will
vary by model; test a v2 `next_step` wording with a post-read step
("then retry / switch / escalate as the error requires") — the current
wording stalls the agent after the state read; publish this repo and
link it from UCP #1179.

**For the paper update:** Section 6 says the evaluation is "designed,
not yet run." Once the LLM evaluation exists, replace that framing with
the measured numbers, add the threats-to-validity discussion the results
support (simulated provider, one protocol, modeled fees), and cite the
harness repo. The C finding changes the story: the instruction flips
the state check but the current wording breaks task completion, so the
paper must report both halves, not just the flip. Do not update the
paper from the rule-based pilot — its numbers are a mechanics check,
not a finding.

## Layout

```
run_pilot.py                 # pilot entry point (rule-based agent)
run_llm.py                   # LLM evaluation entry point (OpenAI model)
probe_faultscope.py          # why the model ignores fault_scope + variants
probe_merge_fields.py        # two fields vs one merged field
probe_clean_minimal.py       # minimal do_not_retry + next_step only
error_eval/
  provider.py                # simulated payment provider + ledger
  errors.py                  # condition A vs B vs C error payloads (fault_scope retired)
  scenarios.py               # five Table 2 scenarios + task generation
  agent.py                   # pluggable Agent interface + rule-based pilot agent
  llm_adapter.py             # OpenAI-compatible adapter (stubbed)
  openai_adapter.py          # OpenAI chat-completions adapter (local credential helper)
  runner.py                  # task execution, metrics, pass@1/pass@5
  results/                   # pilot + LLM + probe outputs (JSON)
tests/
  test_harness.py            # smoke tests incl. duplicate + A-vs-B controls
```
