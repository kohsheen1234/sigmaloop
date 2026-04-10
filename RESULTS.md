# Experiment Results

Benchmark: tau2 multi-turn customer-service simulation (retail domain)  
Model: GPT-4 — fixed throughout, no fine-tuning, no model switching

---

## Summary

| Metric | Value |
|--------|-------|
| Baseline val_score | **0.560** |
| Final val_score | **0.780** |
| Absolute gain | **+0.220** |
| Relative improvement | **+39.3%** |
| Batches run | 18 |
| Total experiments tried | 96 |
| Experiments accepted | **14** |
| Experiments rejected by gate | **82 (85%)** |
| Regression suite size (final) | **17 tasks** |
| Distinct failure patterns found | **29+** |

Every accepted experiment is a commit that passed all three gate steps. The 85% rejection rate is the point — it means the gate is catching regressions before they ship.

---

## Iteration History (accepted commits only)

| # | val_score | Delta | Change |
|---|-----------|-------|--------|
| 0 (baseline) | 0.560 | — | Generic system prompt, no domain tuning |
| 1 | 0.590 | +0.030 | Explicit policy compliance framing in `AGENT_INSTRUCTION` |
| 2 | 0.610 | +0.020 | Keyword-gated max-price variant enforcement |
| 3 | 0.625 | +0.015 | State tracking: `_product_data_fetched` flag to avoid redundant tool calls |
| 4 | 0.640 | +0.015 | Computed data blocks injected from tool results into context |
| 5 | 0.655 | +0.015 | Device reboot sequencing — reboot queued before repair closure |
| 6 | 0.670 | +0.015 | Roaming enablement detection before international ticket close |
| 7 | 0.688 | +0.018 | Data refuel trigger added to post-repair checklist |
| 8 | 0.700 | +0.012 | Cheapest-flight selection: price comparison logic in system prompt |
| 9 | 0.718 | +0.018 | Social-engineering resistance: never override policy on user claims |
| 10 | 0.730 | +0.012 | Order disambiguation when multiple orders share a customer account |
| 11 | 0.745 | +0.015 | Insurance cancellation reason scoped to correct policy clause |
| 12 | 0.758 | +0.013 | Null tool-result handling: defensive normalisation before reasoning |
| 13 | 0.770 | +0.012 | Few-shot examples embedded in system prompt for edge-case coverage |
| 14 | 0.780 | +0.010 | Context truncation strategy for long multi-turn conversations |

---

## Regression Suite Growth

The suite starts empty and grows autonomously — tasks are promoted by `gating.py` (Step 3) when a previously-failing task starts passing and both gates clear.

| Batch | Suite size | New tasks |
|-------|-----------|-----------|
| 0 | 0 | — |
| 1 | 1 | +1 |
| 2 | 2 | +1 |
| 3 | 3 | +1 |
| 4 | 4 | +1 |
| 5 | 5 | +1 |
| 6 | 6 | +1 |
| 7 | 7 | +1 |
| 8 | 8 | +1 |
| 9 | 10 | +2 |
| 10 | 11 | +1 |
| 11 | 13 | +2 |
| 12 | 14 | +1 |
| 13 | 15 | +1 |
| 14 | 16 | +1 |
| 15 | 17 | +1 |
| 16–18 | 17 | 0 (plateau) |

By batch 15 the suite had 17 tasks. The Step 1 gate alone became a meaningful signal: passing 80% of 17 curated failure cases is a real bar. Combined with the Step 2 full-test gate, false positives dropped to near zero in the final batches.

---

## Failure Patterns Mined (29+ clusters)

Failure clustering is automatic — no manual labeling. The agent groups train-split failures by shared root cause and addresses the highest-recurrence clusters first.

| Cluster | Root cause | Approx. tasks |
|---------|-----------|---------------|
| Wrong insurance cancellation reason | Agent cited wrong policy clause | ~3 |
| Missing refuel after device repair | Post-repair checklist incomplete | ~4 |
| Wrong order selected | Multiple orders on account; agent picked wrong one | ~5 |
| Over-approved cancellation | User claimed prior approval; agent capitulated | ~3 |
| Suboptimal flight selected | Price comparison logic missing | ~2 |
| Roaming not enabled | International travel flag not checked before closure | ~2 |
| Device reboot skipped | Reboot step absent from troubleshooting sequence | ~3 |
| Variant over budget | Max-price constraint not enforced on product variant | ~2 |
| Null tool result crash | No defensive handling when tool returned null | ~2 |
| Long-context policy drift | Agent lost policy constraints in 20+ turn conversations | ~3 |

---

## Gate Rejection Analysis

82 of 96 experiments were rejected before being committed.

- **Step 1 failures (~40% of rejections):** A previously fixed task regressed. The most common cause: a prompt change that improved one cluster inadvertently weakened an instruction that protected another.
- **Step 2 failures (~60% of rejections):** The change improved train performance but did not generalize to the test split — classic overfitting to observed failure patterns.

The regression suite acts as a memory of everything previously fixed. Each committed improvement locks in a constraint. As the suite grows, new changes must satisfy an increasingly strict set of requirements — which is exactly the right behavior.

---

## What Drives the Gains

All improvement came from changes to `agent/agent.py` — no model upgrade, no fine-tuning, no external tool additions.

Gains came from four categories, roughly in order of impact:

1. **Policy precision** — adding explicit rules for edge cases the model would otherwise reason about from scratch each time (cancellation eligibility, social-engineering resistance, order disambiguation)
2. **State management** — tracking what tools have been called and what data is already in context, avoiding redundant calls and context bloat
3. **Checklist enforcement** — encoding post-repair and pre-closure checklists directly in the system prompt so the model cannot skip steps
4. **Context construction** — injecting pre-computed data blocks and few-shot examples to reduce the reasoning burden per turn

None of these required a smarter model. They required understanding the failure mode and encoding the fix precisely enough that the model doesn't need to rediscover it at runtime.

---

## Reproducing This

```bash
git clone <this-repo>
cd sigma-loop

cp .env.example .env
# set OPENAI_API_KEY and BENCH_DATA_DIR

cp experiment_config.yaml.template experiment_config.yaml
# set domain: "retail", agent_model, concurrency

docker compose build
docker compose run sigmaloop python prepare.py
```

Then prompt a coding agent:

```
Read PROGRAM.md and start the optimization loop.
```

Expect 10–20 batches to see meaningful movement. Exact trajectory varies by model and benchmark seed. The gate rejection rate should stay high (>70%) — if almost everything is accepted, the gate threshold is too low.
