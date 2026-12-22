# GCP v4 Reference Results — Arm A Validation of NVFlare PR #6057 (`fix/restore-state-release-memory`)

Apples-to-apples re-run of [v3 `A-profile`](../gcp-v3/README.md#2-arm-a-memory-leak--cpu-profiling---mode-a---n-5---rounds-6---workers-8) on GCP `g2-standard-24` (24 vCPUs, 96 GB host RAM, 2x NVIDIA L4 23 GB, `--gpus 0,1`, `bf16-mixed`, `openfold3==0.5.0`, `torch==2.15.0+cu132`, `pytorch-lightning==2.6.6`), changing **only** the NVFlare branch from `NVIDIA/NVFlare@main` (`2.10.0rc1+1.g1c8866cd1`) to **`rfilgueiras/NVFlare@fix/restore-state-release-memory`** (PR `#6057`, commit `630da0bc` with `self.optimizer_states.clear()`).

- **Dataset:** 616 train / 5 val (`101m`, `102l`, `102m`, `103l`, `104l`) public PDB + OpenProteinSet MSAs (`of3/runner.yml`).
- **Command:** `--mode A --n 5 --rounds 6 --workers 8 --precision bf16-mixed` (`site-1` under `memray run --native`, `site-2` under `tracemalloc(5)`).

---

## 1. Side-by-Side Comparison: v3 (`NVIDIA/NVFlare@main`) vs v4 (`PR #6057`)

| Metric | v3 (`NVIDIA/NVFlare@main`) | v4 (`PR #6057`, `fix/restore-state-release-memory`) | Delta (v4 vs v3) |
|---|---|---|---|
| **Rounds survived before OOM** | **3 full rounds** (host OOM-kill in Rd 4, exit 247) | **3 full rounds** (host OOM-kill in Rd 4, exit 247) | Same (3/6 rounds) |
| **`site-1` Anon RSS: Rd 1 / Rd 2 / Rd 3 (MB)** | `12,098` / `16,049` / `17,589` | `12,037` / `15,216` / `16,750` | `-61` / `-833` / **`-839 MB`** |
| **`site-1` Anon RSS delta (Rd 1->2 / Rd 2->3)** | `+3,951` / `+1,540` MB | **`+3,179`** / `+1,534` MB | **`-772 MB`** on Rd 1->2 |
| **`site-2` Anon RSS: Rd 1 / Rd 2 / Rd 3 (MB)** | `12,328` / `17,646` / `19,616` | `12,615` / `16,706` / `17,806` | `+287` / `-940` / **`-1,810 MB`** |
| **`site-2` Anon RSS delta (Rd 1->2 / Rd 2->3)** | `+5,318` / `+1,970` MB | **`+4,091`** / **`+1,100`** MB | **`-1,227`** / **`-870 MB`** |
| **`site-2` `tracemalloc` (Rd 1 / Rd 2 / Rd 3)** | `818.1` / `817.3` / `989.4` MB | `818.06` / `816.98` / `817.21` MB | Flat (`+0.23` vs `+172.1 MB` at Rd 3) |
| **`memray` Peak Memory (`memray_stats.txt`)** | `36.440 GB` (`409.741 GB` total) | **`32.774 GB`** (`400.168 GB` total) | **`-3.666 GB`** (`-10.1%`) |
| **`memray` High-Watermark (`memray_leaks_py.txt`)** | `33.937 GB` | **`30.523 GB`** | **`-3.414 GB`** (`-10.1%`) |
| **HWM `torch/storage.py:264(clone)`** | `3,707.0 MB` | **`449.4 MB`** | **`-3,257.6 MB`** (`8.25x` lower) |
| **HWM `torch/optim/optimizer.py:838`** | `2,469.6 MB` | **`1,029.6 MB`** | **`-1,440.0 MB`** (`2.40x` lower) |
| **OOM-kill `anon-rss` (`A_dmesg.txt`)** | `36,304,324 kB` (`python`) | `40,526,044 kB` (`python`) + `19,167,468 kB` (`site-2`) | Host OOM in Rd 4 |

---

## 2. Key Findings

1. **PR #6057 (`self.optimizer_states.clear()`) works as intended on the `RestoreState` retention:**
   - At the `memray` high-watermark, `torch/storage.py:264(clone)` drops from **`3,707.0 MB` -> `449.4 MB`** (`-3.26 GB`) and `torch/optim/optimizer.py:838(_process_value_according_to_param_policy)` drops from **`2,469.6 MB` -> `1,029.6 MB`** (`-1.44 GB`).
   - Total `memray` peak memory drops by **`3.67 GB`** (`36.440 GB` -> `32.774 GB`), `site-2` `Anonymous` RSS at Round 3 is **`1.81 GB` lower** (`17,806 MB` vs `19,616 MB`), and `site-2` `tracemalloc` stays completely flat (`818.06 -> 816.98 -> 817.21 MB`).
   - Note: `restore_cb_optimizer_states_len` logged right after `trainer.fit()` (`on_fit_end`) is `1` at every round (one backup for the upcoming round, cleared at `on_fit_start`).
2. **Why Arm A still OOM-kills in Round 4 on a 94 GiB host:**
   - Even with `RestoreState.optimizer_states` cleared on `on_fit_start`, repeated `trainer.fit()` calls still incur **`+3.18–4.09 GB`** on Round 1 -> Round 2 and **`+1.10–1.53 GB`** on Round 2 -> Round 3 per site from non-`RestoreState` per-`fit()` native/allocator churn (`torch/cuda/__init__.py:616(_lazy_init)` `4,216.4 MB`, OpenFold3 `ExponentialMovingAverage.init_params` `3,012.5 MB`, `grad_manager._sync_and_average_grads` `2,816.0 MB` + `1,954.8 MB`, NVFlare `np_downloader` `2,180.2 MB`).
   - Across two concurrent sites + DataLoader worker spikes during Round 4, total host memory still exhausts the 94 GiB `g2-standard-24` node. Step mode (Arm B, single `trainer.fit()`) eliminates this per-`fit()` churn completely (`11.2–11.9 GB` flat peak RSS).
