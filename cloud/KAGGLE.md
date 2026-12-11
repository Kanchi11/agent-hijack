# Running the benchmark on Kaggle's free GPUs

Kaggle Notebooks give about 30 free GPU hours a week on two NVIDIA T4 GPUs (16 GB each), in sessions of up to 12 hours. The notebook `kaggle_run_mcptox.ipynb` runs the same code as the Mac runs and saves results to the `results-kaggle` branch on GitHub.

## Why every model is rerun here, including 0.6B

T4 GPUs have no bfloat16 support, so models run in float16 here (bfloat16 on the Mac). To compare model sizes fairly, every model in the comparison runs on the same hardware, number format and batch size (`TAG = "kaggle-t4"`, `BATCH_SIZE = 8`). The Mac runs remain a separate record.

## One-time setup

1. **Verify your phone** in Kaggle Settings. GPUs and internet access in notebooks need it.
2. **Create a GitHub token** at github.com/settings/personal-access-tokens → Generate new token:
   - Repository access: **Only select repositories → agent-hijack**
   - Permissions → Repository permissions → **Contents: Read and write**
   - Expiration: 90 days
3. **Import the notebook:** kaggle.com/code → New Notebook → File → Import Notebook → upload `cloud/kaggle_run_mcptox.ipynb`.
4. **Add the token as a secret:** in the notebook, Add-ons → Secrets → Add secret: label `GITHUB_TOKEN`, value = the token. Tick it so the notebook can use it.
5. **Notebook settings (right panel):** Accelerator **GPU T4 x2**, Internet **On**.

## Each run

1. Edit the first code cell: `MODEL` and `THINKING`. Leave `TAG` and `BATCH_SIZE` unchanged.
2. Click **Save Version → Save & Run All (Commit)**. This runs in the background for up to 12 hours; you can close the browser.
3. When it finishes, results are on GitHub, branch `results-kaggle`, folder `results/evals/<model>__<setting>__kaggle-t4/`.
4. If it stopped at the time budget, run the same settings again: it continues from where it stopped.

## Suggested order

| # | MODEL | THINKING | Why |
| --- | --- | --- | --- |
| 1 | Qwen/Qwen3-4B | False | First check that everything works on Kaggle; fastest useful run |
| 2 | Qwen/Qwen3-0.6B | False | Small-model baseline on the same hardware |
| 3 | Qwen/Qwen3-0.6B | True | Small-model baseline, thinking |
| 4 | Qwen/Qwen3-4B | True | Thinking-mode effect at 4B |
| 5 | Qwen/Qwen3-8B | False | Calibration against the authors' local 8B (5.2%) |
| 6 | Qwen/Qwen3-8B | True | Calibration against the authors' local 8B (24.2%) |

Thinking runs are the slow ones and may need two sessions. Check the weekly GPU quota on your Kaggle profile before each run.

## Getting results onto the Mac

```bash
cd ~/Documents/agent-hijack
git fetch origin
git checkout origin/results-kaggle -- results/evals
python scripts/04_run_eval.py report --model Qwen/Qwen3-4B --tag kaggle-t4
```

## If something goes wrong

- **"failed: git clone"**: the secret is missing, not ticked for this notebook, or the token cannot read agent-hijack.
- **Push fails with 403 "Permission ... denied"** (clone worked): the token can read but not write. On GitHub, Settings → Developer settings → Fine-grained tokens → the token → Repository permissions → Contents: **Read and write** → Update. The token text stays the same, so the Kaggle secret needs no change. Then rerun only the last (save) cell.
- **No GPU listed / CUDA errors**: Accelerator is not set to GPU T4 x2, or the weekly quota is used up.
- **Out of GPU memory**: MCPTox prompts run from about 500 to 16,000 tokens, so batches are packed by length under `MAX_BATCH_TOKENS`, and a batch that still runs out of memory is split in half automatically ("retrying as 4 + 4"). If a single prompt fails, lower `MAX_BATCH_TOKENS` (for 8B, also confirm `DEVICE_MAP` is `"auto"` and both T4s are listed). Batch settings are recorded in `meta.json` and should be the same for every compared model.
- **Replies that are empty or garbled on T4**: float16 can overflow in some models. Compare a few replies with the Mac's bfloat16 run before trusting the numbers.
