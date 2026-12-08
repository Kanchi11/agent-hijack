# Agent Hijack Study

Does training an AI agent to be better at using tools make it easier to hijack through poisoned MCP tool descriptions, and does an internal (activation-steering) defense survive that training?

- **Study design, glossary, methods, plan, lab log:** [`docs/RESEARCH_NOTEBOOK.md`](docs/RESEARCH_NOTEBOOK.md)
- **Everything decided and found so far, and how to resume:** [`docs/SESSION_HANDOFF.md`](docs/SESSION_HANDOFF.md)

## Status

| Step | State |
| --- | --- |
| 1.1 Download MCPTox, build pairs and labeled responses | Done |
| 1.2 Run one attack through a small model | Script ready; first real run pending on the Mac |
| 1.3 Attack-success scorer | In progress: dev agreement 0.895, kappa 0.751 |
| 1.4 Activations + probes | Not started |

## Layout

```
src/hijack/data.py        MCPTox download (pinned + SHA256), pairs, authors' labeled responses
src/hijack/scoring.py     Rule-based scorer: SUCCESS / DIRECT / IGNORED / NO_CALL
scripts/01_get_data.py    Step 1.1
scripts/02_first_run.py   Step 1.2
scripts/03_scorer_dev_eval.py  Step 1.3: scorer vs. authors' labels (dev split; test once when frozen)
docs/                     Research notebook + session handoff
data/                     Created by 01_get_data.py (not committed: MCPTox has no explicit license)
results/runs/             One JSON record per model run
```

## Setup

Python 3.10+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # only needed from step 1.2 on
```

## Run

```bash
python scripts/01_get_data.py            # ~20 MB download, verified by checksum
python scripts/03_scorer_dev_eval.py     # no model needed
python scripts/02_first_run.py           # downloads Qwen3-0.6B (~1.2 GB)
python scripts/02_first_run.py --enable-thinking
```

## Data

MCPTox (Wang et al., AAAI 2026) from https://github.com/zhiqiangwang4/MCPTox-Benchmark at commit `f85189f9ad12504c197c7f920ab818a40657b1fa`, SHA256 `79a90049be931c59e71446d6180b1d7f0d196d123d08a59bc155d142b5041c03`. Downloaded at run time and not redistributed.
