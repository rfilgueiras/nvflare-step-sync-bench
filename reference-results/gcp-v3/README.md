# GCP v3 Reference Results (`B-w0` Control + Arm A Memory-Leak Profiling)

Measured on GCP `g2-standard-24` (24 vCPUs, 96 GB host RAM, 2x NVIDIA L4 23 GB, `--gpus 0,1`, `bf16-mixed`, `openfold3==0.5.0`, `torch==2.15.0`, `pytorch-lightning==2.6.6`, `nvflare==2.10.0rc1+1.g1c8866cd1`).

---

## 1. `B-w0` GPU-Starvation Control vs v2 `B-w8` & `A-w8`

All three runs use the same 616–617 train / 5 val (`101m`, `102l`, `102m`, `103l`, `104l`) public PDB + OpenProteinSet MSA dataset, `N=5` local steps/round, `bf16-mixed`, `persistent_workers=False`.

| Metric | v3 `B-w0` (step mode, `num_workers=0`, 5 rds) | v2 `B-w8` (step mode, `num_workers=8`, 5 rds) | v2 `A-w8` (fit/round, `num_workers=8`, 7 rds pre-OOM) |
|---|---|---|---|
| `fits` per site | **1** | **1** | 7 (1/round) |
| Wall time / round (s) | **258.7 / 260.3** | 269.5 / 264.5 | 395.0 / 394.8 |
| DataLoader startup `loader_times` (s) | **`[2.35]` / `[2.38]`** | `[4.63]` / `[5.88]` | `[1.45, 59.38, ..., 91.10]` (426.0 s total/site) |
| Mean `train_step_s` (s) | **18.54** | 18.83 | 18.74 |
| Mean `val_s` / round (s) | **134.67** | 136.75 | 121.42 |
| Peak host RSS / site (GB) | **11.52 / 11.65** (11,796 / 11,930 MB) | 11.27 / 11.19 | 17.75 / 17.75 (host OOM at 44.6–46.0 GB `anon-rss`) |
| Peak GPU alloc (MB) | 15,775 / 15,800 | 15,830 / 15,829 | 16,427 / 16,426 |
| Active GPU utilization (`B-w0`) | **66.4% / 67.0%** mean (88% / 85% median; 17% / 15% zero-util samples) | — | — |

**Key takeaway (`B-w0` vs `B-w8`):** With `num_workers=0` in step mode (`B-w0`), single-threaded CPU featurization does **not** starve the L4 GPUs on this workload: `train_step_s` (18.54 s vs 18.83 s) and `per_round_s` (259.5 s vs 267.0 s) match `B-w8`, and one-time DataLoader startup drops from 5.25 s to 2.36 s because no worker pool is spawned. GPU utilization averages 66.4–67.0% (85–88% median) with only 15–17% zero-util samples during batch prep.

---

## 2. Arm A Memory-Leak & CPU Profiling (`--mode A --n 5 --rounds 6 --workers 8`)

`site-1` ran under `memray run --native` and `site-2` ran under `tracemalloc(5)`, with per-round `/proc/self/smaps_rollup`, child `pt_data_worker` RSS, `gc.get_count()`, and `torch.cuda.memory_allocated()` logged after every `trainer.fit()`. `py-spy` (`--subprocesses --rate 50 -d 180`) sampled `site-1` during Round 2–3.

### Per-round memory progression (before Round-4 host OOM-kill)

| Round | `site-1` Anon (MB) | `site-1` RSS (MB) | `site-2` Anon (MB) | `site-2` RSS (MB) | `site-2` `tracemalloc` (MB) | `child_rss` (MB) | `cuda_alloc` (MB) |
|---|---|---|---|---|---|---|---|
| 1 | 12,098 | 13,001 | 12,328 | 13,205 | 818.1 | 26.2 | 3,719.5 |
| 2 | **16,049 (+3,951)** | 16,950 | **17,646 (+5,318)** | 18,522 | 817.3 (-0.8) | 26.2 | 3,720.5 |
| 3 | **17,589 (+1,540)** | 18,489 | **19,616 (+1,970)** | 20,492 | 989.4 (+172.1) | 26.2 | 3,720.5 |
| 4 (OOM) | Peak **36.44 GB** (`memray_stats`) | — | — | — | — | — | — |

- **`site-2` `tracemalloc` stayed flat (818 MB -> 817 MB) across Round 1 -> Round 2 while `Anonymous` RSS jumped +5.32 GB**, proving the growth is in **native C++/PyTorch/glibc tensor storage allocations**, not leaked Python heap objects.
- `child_rss` after `trainer.fit()` returned was 26 MB (2 `forkserver`/tracker processes), confirming workers exit cleanly between rounds.

### Root Cause from `memray --native` (`memray_site-1.bin`, 409.7 GB cumulative, 33.94 GB high-watermark)

The top high-watermark Python+native allocation stacks in `memray_leaks_py.txt` identify the exact mechanism:

1. **NVFlare `RestoreState` callback (`nvflare/app_opt/lightning/callbacks.py:36,51`) — `3.71 GB` + `2.47 GB` at high-watermark:**
   - At the end of every `trainer.fit()` (`on_fit_end`, line 51), `RestoreState` executes `self.optimizer_states = [deepcopy(opt.state_dict()) for opt in trainer.optimizers]`, cloning all fp32 AdamW optimizer states to CPU (`torch/storage.py:264(clone)` -> **3,707.0 MB**).
   - At the start of the next round (`on_fit_start`, line 36), `RestoreState` calls `trainer.strategy.load_optimizer_state_dict(...)` (`optimizer.py:838(_process_value_according_to_param_policy)` -> **2,469.6 MB**), and **never clears `self.optimizer_states`**, pinning both the CPU backup and live optimizer state across every round.
   - Note: Round 1 has `len(self.optimizer_states) == 0` in `on_fit_start`, which is why the +3.95–5.32 GB step jump occurs specifically on Round 1 -> Round 2.
2. **Per-round `trainer.fit()` + OpenFold3 + NVFlare native churn:**
   - Repeated `trainer.fit()` calls re-trigger OpenFold3 `ExponentialMovingAverage.init_params` (`exponential_moving_average.py:67(clone_param)` -> **3,011.4 MB**), `grad_manager._sync_and_average_grads` (`_flatten_dense_tensors` -> **2,850.1 MB**, `grad_manager.py:396` -> **1,986.8 MB**), NVFlare `np_downloader.py` weight deserialization (**2,180.2 MB**), and CUDA lazy init / PyTorch CPU allocator retention (**4,216.1 MB**), accumulating to 36.44 GB peak on `site-1` and triggering the Linux OOM killer (`A_dmesg.txt`: `anon-rss:36304324kB`).
3. **CPU profiling (`py-spy`, 8,124 samples during Rounds 2–3):**
   - `multiprocessing.forkserver` (`_serve_one`, PIDs `20144` / `22004`) accounts for 9.6% of total sampled CPU time across subprocesses during the 59–70 s `loader_times` respawn, alongside OpenFold3's `DiffusionTransformerBlock` / `PairFormerBlock` activation-checkpointing recomputation (`~10%` inclusive).

**Why Arm B eliminates this:** Step mode (`flare.patch(trainer, sync_every_n_steps=N)`) runs a single `trainer.fit()` for the entire job, so `RestoreState.on_fit_end` / `on_fit_start` never fire between rounds, optimizer/EMA/grad-manager buffers are allocated once, and DataLoader workers are spawned once (11.2–11.9 GB flat peak RSS).
