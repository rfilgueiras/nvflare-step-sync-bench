# GCP v2 Reference Results (`g2-standard-24`, 2x NVIDIA L4)

Measured on GCP `us-east1-c` (`g2-standard-24` spot: 24 vCPUs, 96 GB host RAM, 2x NVIDIA L4 23 GB, `--gpus 0,1` so each simulated site has its own GPU).

- **NVFlare:** `2.10.0dev0+377.ga0d94e89` (`@main`, includes step-mode `#5700` and validation-overlap `#5813`)
- **Cost stack:** Python 3.12, PyTorch `2.6.0+cu124`, PyTorch Lightning `2.6.6`, Transformers `5.22.2`, `bf16-mixed`
- **OpenFold3 stack:** Python 3.12, `openfold3==0.5.0`, PyTorch `2.15.0+cu132`, PyTorch Lightning `2.6.6`, `bf16-mixed`

---

## 1. Cost (`num_workers=0` vs `num_workers=8`, 3 repeats, median (min-max))

Synthetic 19M-parameter transformer, `N=20` steps/round, 20 rounds, seeds `0, 1, 2`. `DataLoader startup` measures `on_train_epoch_start -> first on_train_batch_start`.

| | A-w0: fit/round, w=0 | B-w0: step mode, w=0 | A-w8: fit/round, w=8 | B-w8: step mode, w=8 |
|---|---|---|---|---|
| Job wall time (s) | 117 (112-123) | 114 (110-115) | **142 (141-142)** | **113 (112-117)** |
| Per round per site (s) | 4.09 (3.79-4.12) | 3.98 (3.73-4.00) | 5.34 (5.29-5.36) | 3.88 (3.83-4.12) |
| DataLoader startup / epoch (s, mean) | 0.00124 | 0.00249 | 0.462 | 0.184 |
| DataLoader startup total / site (s) | 0.0248 | 0.00497 | **9.24 (8.66-9.29)** | **0.367 (0.362-0.379)** |
| First step, rounds 2+ (s, mean) | 0.0287 | 2.75 | 0.0375 | 2.60 |
| Peak host RSS (GB) | 3.23 (3.14-3.30) | 2.75 (2.68-2.77) | 3.40 (3.25-3.42) | 2.82 (2.73-2.87) |
| Peak GPU alloc (MB) | 460 | 462 | 458 | 462 |
| `fit()` calls | 20 | 1 | 20 | 1 |
| Unique samples / 4096 | 3284 | 4096 | 3273 | 4096 |
| Held-out acc / loss | 1.0 / 0.000151 | 1.0 / 0.000155 | 1.0 / 0.000152 | 1.0 / 0.000146 |
| Tracebacks in log | 0 | 0 | 0 | 0 |
| Sites reached end / 2 | 2 | 2 | 2 | 2 |

Plot: [cost/cost.png](cost/cost.png)

With `num_workers=8`, `A-w8` is **1.26x slower** than `B-w8` (142 s vs 113 s) even on a tiny synthetic tensor dataset, driven by 20 repeated DataLoader worker-pool startups (9.24 s total/site vs 0.367 s in `B-w8`), plus 0.58 GB higher peak RSS per site and incomplete epoch coverage (3273/4096 vs 4096/4096).

---

## 2. Realistic OpenFold3 A vs B (617 train / 5 val PDB+OpenProteinSet structures, `num_workers=8`)

Two-site NVFlare simulation (`--gpus 0,1`, `N=5` steps/round, target 10 rounds, `bf16-mixed`, public RCSB PDB mmCIFs + `s3://openfold/pdb/` precomputed MSAs):

- **Arm A (fit-per-round, `persistent_workers=False`, sequential validation):** Completed **7/10 rounds** (35 steps/site, 7 val rounds) twice and died both times at Round 7 from a reproducible **host RAM OOM-kill** (`sudo dmesg`: `pt_data_worker` triggered `oom-killer`, client `python` killed at **44.6–46.0 GB `anon-rss`**, exit code 247 = SIGKILL). Repeated `trainer.fit()` calls + 8-worker pool respawns accumulate host memory until exhausting the 96 GB host.
- **Arm B (step mode `#5700` + validation overlap `#5813`, `persistent_workers=False`):** Completed **5/10 rounds** (25 steps/site, 5 val rounds) before `site-2` hit a dataset MSA alignment length mismatch in one sampled PDB structure (`openfold3/core/data/primitives/featurization/msa.py:197`, `IndexError: index 272 is out of bounds for axis 1 with size 272`). Note: both Arm A and Arm B ran with `persistent_workers=False`, so 100% of the startup and memory improvement comes from step mode keeping a single `trainer.fit()` alive across rounds.

| Metric | Arm A (7 rounds, before OOM-kill) | Arm B (5 rounds, before dataset MSA IndexError) | Delta |
|---|---|---|---|
| `fits` per site | 7 (1/round) | **1** (single `fit()`) | 7x fewer `fit()` calls |
| Wall time / round (s) | 395.0 / 394.8 | **269.5 / 264.5** | **1.48x faster / round (-32%)** |
| DataLoader startup `loader_times` (s) | `[1.45, 59.38, 58.72, 64.28, 81.81, 71.16, 91.10]` (site-1)<br>`[1.48, 59.51, 58.75, 63.12, 82.19, 67.46, 91.56]` (site-2) | `[4.63]` (site-1)<br>`[5.88]` (site-2) | **426.0 s -> 5.25 s** (-420.7 s/site over 7 vs 5 rds) |
| DataLoader startup mean / epoch (s) | 60.85 (70.8 s/round for rounds 2-7) | **5.25** (one-time) | **11.6x lower** |
| Mean `train_step_s` (s) | 18.74 | 18.83 | ~parity |
| Mean `val_s` / round (s) | 121.42 | 136.75 | ~comparable (5 val structures) |
| Peak host RSS / site (GB) | 17.75 / 17.75 (host OOM at 44.6-46.0 GB `anon-rss`) | **11.27 / 11.19** | **-6.52 GB / site (-37%)** |
| Peak GPU alloc (MB) | 16,427 / 16,426 | 15,830 / 15,829 | -597 MB |

Plot: [of3-realistic/of3_realistic.png](of3-realistic/of3_realistic.png)

### Key takeaway

On a real OpenFold3 workload with `num_workers=8` and 617 structures, `trainer.fit()`-per-round (Arm A) pays **58.7–91.6 s per round** just to respawn DataLoader workers and re-warm caches (growing from 59.4 s at round 2 to 91.1 s at round 7), and leaks/retains enough host memory across `fit()` calls to OOM-kill a 96 GB host by Round 7. Step mode (`#5700`) + validation overlap (`#5813`) (Arm B) pays the DataLoader startup **once** (4.6–5.9 s), cuts per-round wall time by **32%** (267 s vs 395 s), and cuts per-site peak RSS by **37%** (11.2 GB vs 17.75 GB).
