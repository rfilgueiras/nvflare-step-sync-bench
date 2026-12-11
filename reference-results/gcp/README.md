# GCP Reference Results (`g2-standard-24`, 2x NVIDIA L4)

Regenerated on GCP `europe-west1-b` (`g2-standard-24`: 24 vCPUs, 96 GB RAM, 2x NVIDIA L4 23 GB, `--gpus 0,1` so each simulated site has its own GPU).

- **Benchmark commit:** `fdf48650f72589f35bb67574a0cc94682e324f6a`
- **NVFlare:** `ac13fd3` (`feat/lightning-step-sync-upstream`)
- **Stack:** Python 3.12.3, PyTorch `2.6.0+cu124`, PyTorch Lightning `2.6.6`, Transformers `5.22.2`, `bf16-mixed`
- **Seeds:** `0, 1, 2` for `cost` (3 repeats); `0, 1` for `quality` (2 repeats, 16 runs)

## Cost (synthetic 19M transformer, N=20, 20 rounds, 3 repeats, median (min-max))

| | A-w0 | B-w0 | A-w2 | B-w2 |
|---|---|---|---|---|
| Job wall time (s) | 109 (109-110) | 112 (112-114) | 123 (123-126) | 114 (114-114) |
| Per round per site (s) | 3.73 (3.71-3.76) | 3.89 (3.88-3.89) | 4.41 (4.39-4.59) | 3.95 (3.95-3.96) |
| First step, rounds 2+ (s, mean) | 0.0277 | 0.0478 | 0.0359 | 0.0484 |
| Peak host RSS (GB) | 3.28 | 2.80 | 3.41 | 2.77 |
| Unique samples /4096 | 3284 | 4096 | 3273 | 4096 |
| Tracebacks in log | 0 | 0 | 0 | 0 |

Plot: [cost/cost.png](cost/cost.png)

### Worker-start-up comparison vs AMD reference

On the AMD Radeon 8060S reference machine (`num_workers=2`), fit-per-round (`A`) was 4.18x slower than step mode (`B`) (378 s vs 90.4 s) because spawning DataLoader workers on every `fit()` call added 7.65 s to the first step of rounds 2+ (vs 0.040 s in `B`). On GCP `g2-standard-24` (24 vCPUs, 2x L4), the `first step, rounds 2+` mean drops to 0.0359 s in `A-w2` (vs 0.0484 s in `B-w2`), shrinking the `A-w2` vs `B-w2` wall-time gap from 4.18x to 1.08x (123 s vs 114 s). Faster multi-core process fork/IO on `g2-standard-24` eliminates the worker-start-up bottleneck, leaving `B` with a modest wall-time edge, ~0.64 GB lower peak host RSS per site (2.77 GB vs 3.41 GB), and full dataset coverage (4096/4096 vs 3273/4096 unique samples).

## Quality (ESM2-8M on FLIP SCL, seeds 0 / 1, `--gpus 0,1`)

| Variant | acc | macro-F1 | loss | unique samples site-1 / site-2 | job wall (s) |
|---|---|---|---|---|---|
| A (shuffle on) | 0.678 (0.676-0.681) | 0.476 (0.474-0.478) | 0.976 (0.969-0.983) | 5831 of 6702 / 4282 of 4479 | 160 |
| A0 (restore_state=False) | 0.677 (0.673-0.681) | 0.479 (0.478-0.480) | 0.967 (0.958-0.977) | 5831 of 6702 / 4282 of 4479 | 160 |
| B (step mode, shuffle on) | 0.688 (0.682-0.693) | 0.484 (0.477-0.492) | 0.957 (0.945-0.968) | 6702 of 6702 / 4479 of 4479 | 161 |
| A-once (shuffled once) | 0.672 (0.669-0.675) | 0.490 (0.487-0.493) | 1.049 (1.046-1.052) | 800 of 6702 / 800 of 4479 | 160 |
| B-once (shuffled once) | 0.680 (0.679-0.682) | 0.474 (0.472-0.476) | 0.967 (0.965-0.969) | 6702 of 6702 / 4479 of 4479 | 160 |
| A-sorted (sorted by class) | 0.260 (0.260-0.260) | 0.079 (0.079-0.079) | 3.527 (3.508-3.545) | 800 of 6702 / 800 of 4479 | 161 |
| B-sorted (sorted by class) | 0.291 | 0.045 | 2.295 (2.265-2.326) | 6702 of 6702 / 4479 of 4479 | 161 |
| central (all data, shuffle on) | 0.728 (0.725-0.730) | 0.549 (0.544-0.555) | 0.827 (0.820-0.833) | - | 149 |

Plots: [quality/acc_vs_round.png](quality/acc_vs_round.png), [quality/acc_vs_steps.png](quality/acc_vs_steps.png), [quality/final_metrics.png](quality/final_metrics.png)

## OpenFold3 Pilot (two-site NVFlare, public `single_structure_ft` dataset, `v0.5.0`)

Mechanism check (N=2 steps/round, 3 rounds, `token_budget=256`, `bf16-mixed`, `--gpus 0,1`, random init, 1 validation structure per round):

| Arm | `fits` | Site wall time (s) | Per round (s) | Validation per round (s) | Peak host RSS (GB) | Peak GPU alloc (MB) |
|---|---|---|---|---|---|---|
| A (fit-per-round) | 3 | 336.6 / 336.8 | 112.2 / 112.3 | 28.5 / 28.8 | 15.5 / 15.3 | 13,854 / 13,828 |
| B (step sync) | 1 | 353.4 / 353.2 | 117.8 / 117.7 | 28.3 / 28.5 | 10.4 / 10.3 | 13,825 / 13,858 |

Both arms spend ~28.5 s/round (~25% of round time) in validation on a single structure, while step mode (`B`) cuts peak host RSS per site by ~5.2 GB (33%) by keeping a single `Trainer.fit()` lifecycle across all rounds. No production-scale claims are made from this pilot.
