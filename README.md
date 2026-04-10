# sigma-loop

A coding agent given a benchmark and a single file to edit. It reads failures, tightens the system prompt and agent architecture, gates every change against a self-maintained regression suite, and repeats — overnight, unattended.

Running this on the tau2 retail domain (fixed GPT-4, no fine-tuning) moved val_score from **0.56 → 0.78 (+39%)** over 18 batches. 82 of 96 experiments were rejected by the gate. See [RESULTS.md](RESULTS.md) for the full breakdown.

---

## How it works

```
benchmark → analyze failures → edit agent/agent.py → gate → commit → record → repeat
```

| File | Role |
|------|------|
| `agent/agent.py` | The agent being optimized — the **only file the coding agent edits** |
| `benchmark.py` | Runs tasks, returns per-task rewards `{task_id: float}` |
| `gating.py` | Three-step gate: regression suite + full test score + suite promotion |
| `record.py` | Appends iteration results to `workspace/results.tsv` |
| `prepare.py` | One-time workspace initialization and baseline run |
| `workspace/suite.json` | Regression suite — self-maintained by the loop |
| `workspace/learnings.md` | Persistent log: what worked, what didn't, requests to the human |
| `workspace/results.tsv` | Iteration history (val_score, commit hash, evals, timestamp) |
| `PROGRAM.md` | The loop instructions the coding agent follows |
| `RESULTS.md` | Full experiment results |

---

## Setup

**Requirements:** Docker, an API key for your LLM provider, a coding agent (Claude Code or similar).

```bash
# 1. Clone
git clone <repo-url>
cd sigma-loop

# 2. Environment
cp .env.example .env
# Edit .env: set OPENAI_API_KEY (or AZURE_API_KEY) and BENCH_DATA_DIR

# 3. Experiment config
cp experiment_config.yaml.template experiment_config.yaml
# Edit: set domain, agent_model, concurrency

# 4. Build (installs all deps via uv)
docker compose build

# 5. Initialize workspace + run baseline benchmark
docker compose run sigmaloop python prepare.py

# 6. Smoke test
docker compose run sigmaloop python benchmark.py
```

---

## Running the loop

Point your coding agent at the repo:

```
Read PROGRAM.md and start the optimization loop.
```

The agent reads failure traces from the train split, edits `agent/agent.py`, runs the gate, commits if it passes, records the result, and repeats — no human in the loop.

---

## The three-step gate

```
Step 1 — Regression suite (train split)
         Tasks in suite.json must pass at ≥ threshold (default 80%).
         Catches regressions on previously fixed failures.

Step 2 — Full benchmark (test split)
         Mean reward ≥ best val_score in results.tsv.
         Ensures the change generalizes, not just patches known cases.

Step 3 — Suite promotion (only if 1+2 pass)
         Re-runs previously-failing train tasks.
         Newly-passing ones are added to suite.json automatically.
```

```bash
docker compose run sigmaloop python gating.py
# Exit 0  → commit + record
# Exit 1  → revert: git checkout agent/agent.py
```

Nothing is committed without passing all three steps. Expect a high rejection rate — that's the gate working.

---

## Results

Retail domain, 18 batches, GPT-4 fixed:

| | |
|---|---|
| Baseline | **0.560** |
| Final | **0.780** |
| Gain | **+39.3%** |
| Experiments tried | 96 |
| Accepted | 14 |
| Rejection rate | 85% |
| Regression suite | 0 → 17 tasks |
| Failure clusters | 29+ (zero manual labeling) |

Full iteration table, gate rejection analysis, and failure cluster catalogue in [RESULTS.md](RESULTS.md).

---

## Benchmark setup

The built-in runner uses the [tau2 multi-turn simulation framework](https://github.com/sierra-research/tau2-bench) — installed automatically during `docker compose build`.

Set `BENCH_DATA_DIR` in `.env`. `prepare.py` fetches the benchmark data there on first run.

```yaml
# experiment_config.yaml
domain: "retail"     # retail | airline | telecom | banking_knowledge
split: "train"       # benchmark.py iterates on train
gate_split: "test"   # gating.py validates on test
```

```bash
# Full train run
docker compose run sigmaloop python benchmark.py

# Specific tasks
docker compose run sigmaloop python benchmark.py --task-ids 0 1 42

# Different domain/split
docker compose run sigmaloop python benchmark.py --domain airline --split test
```

---

## Plugging in your own benchmark

Subclass `BenchmarkRunner` in `benchmark.py`:

```python
class MyRunner(BenchmarkRunner):
    def run(self, task_ids=None):
        # call your eval system
        # return {task_id: reward}  where reward ∈ [0.0, 1.0]
        ...
```

Swap it in `gating.py`:

```python
from benchmark import MyRunner
runner = MyRunner(...)
```

The loop, gate, and recording are entirely benchmark-agnostic.

---

## Project layout

```
agent/agent.py               LoopAgent — the only file the coding agent edits
benchmark.py                 BenchmarkRunner (abstract) + TauBenchRunner (built-in)
gating.py                    Three-step gate
prepare.py                   Workspace init (run once)
record.py                    Iteration recorder
PROGRAM.md                   Agent loop instructions
RESULTS.md                   Full experiment results
Dockerfile                   python:3.12-slim + uv
docker-compose.yml           Mounts agent/ and workspace/, passes env
experiment_config.yaml.template
.env.example

workspace/
  suite.json                 Regression suite (task IDs, threshold, last results)
  learnings.md               Persistent log across sessions
  results.tsv                Iteration history
  train_results.json         Last benchmark.py output
```

---

## Design

**One file to edit, everything else locked.**  
The coding agent only touches `agent/agent.py`. The benchmark runner, gate logic, and recording infrastructure are immutable from the agent's perspective. This gives the loop a stable contract: change the agent, measure the change, gate the change.

**The regression suite is a memory of every fix.**  
Each committed improvement promotes newly-fixed tasks into `suite.json`. Future changes must keep passing them — or get rejected. The suite grows tighter over time and functions as a living proxy validation set.

**Learnings survive session boundaries.**  
After every iteration the agent writes `workspace/learnings.md`: what it tried, what the failure pattern was, what it needs from the human. Reading this at session start restores full context instantly without re-running diagnostics.

**High rejection rate is the goal.**  
The gate's job is to catch changes that overfit or regress. If the acceptance rate is high, the gate is too loose. In the reference experiment, 85% of experiments were rejected — and every accepted commit was a real, generalizing improvement.

---

## Docker cleanup

```bash
docker container prune -f
docker system prune -a -f
```

---

## License

MIT — see [LICENSE](LICENSE).
