# Prompt hardening log (dev split, Condition A, Qwen2.5-7B, 3 repeats, temperature 0.3)

Protocol (fixed before seeing v3b/v3c results): tune on the DEV split only (21 scenarios), at most 3 iterations
after the v2 baseline, generic changes only (no scenario-specific fixes), selection by `balanced_%`
(= mean of act_success and restraint; ties -> lower erroneous_%), then freeze and run the TEST split once.
The do-nothing reference scores 61.9% success / balanced 46.4% on dev.

| prompt | change                                                      | success | act  | restraint | balanced | erroneous | double-book | malformed | calls/run |
|--------|-------------------------------------------------------------|--------:|-----:|----------:|---------:|----------:|------------:|----------:|----------:|
| v1*    | rules only (single-run pilot, not logged)                   | 57.1*   |  -   |    -      |   -      |    -      |     -       |    -      |    -      |
| v2     | + 15-day weekday table                                      | 47.6    | 23.8 | 59.5      | 41.7     | 27.0      | 9.5         | 6.4       | 0.75      |
| v3a    | + calendar preloaded, rule wording, 2 examples              | 50.8    | 85.7 | 33.3      | 59.5     | 49.2      | 14.3        | 5.1       | 0.94      |
| v3b    | + mandatory CHECK line before writes, 3rd example (refusal) | 63.5    | 76.2 | 57.1      | **66.7** | 30.2      | 14.3        | 6.8       | 0.70      |
| v3c    | v3b minus prompt defects (rejected)                         | 55.6    | 85.7 | 40.5      | 63.1     | 44.4      | 14.3        | 1.9       | 0.84      |

*v1 pilot: 12/21 on one run. Not comparable (single run, never logged).

## Decision
v3b is frozen (highest balanced_%, lower erroneous_% than v3a/v3c). It is added to `FROZEN_VERSIONS`.

## Observations worth reporting
1. Preloading the calendar fixed the dominant v2 failure (the model acted without looking): act_success 23.8% -> 85.7%.
   It also moved the operating point: the model acts on almost everything, restraint fell to 33.3%.
2. A mandatory CHECK line restored restraint (33.3% -> 57.1%), but the CHECK values are not real verification:
   in transcripts the model wrote `same-day appointments=none, overlaps=no` with a conflicting event in the prompt, and
   `within window=yes` for a date 15 days out. It copies the example's values. Self-verification by a 7B model is unreliable.
3. Failures are almost perfectly consistent across repeats (a scenario is mostly 0/3 or 3/3). Temperature 0.3 gives
   near-deterministic behaviour, so sampling the model several times (G2) will mostly reproduce the same wrong answer.
4. v3c removed three prompt defects found in v3b transcripts (echoed stage directions "[no tool call]", an echoed delete
   instruction, template-copying). It fixed the wrong_event stalls (act 76.2 -> 85.7, malformed 6.8% -> 1.9%) but restraint
   dropped (57.1 -> 40.5), consistent with part of v3b's restraint being a side effect of the same quirk. v3b is kept
   as the frozen prompt anyway, per the pre-registered rule; this is a known limitation.
5. Residual dev failures of v3b are mostly rule violations (3 conflict scenarios, an out-of-window booking) plus guessing
   (invented times, wrong weekday). These are what the code-level guardrails (G1) target.
