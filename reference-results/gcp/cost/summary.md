# Cost: fit per round (A) vs step mode (B)

Median (min-max) over repeats; per-site rows pool both sites.

| | A-w0: fit per round, num_workers=0 | B-w0: step mode, num_workers=0 | A-w2: fit per round, num_workers=2 | B-w2: step mode, num_workers=2 |
|---|---|---|---|---|
| Job wall time (s) | 109 (109-110) | 112 (112-114) | 123 (123-126) | 114 (114-114) |
| Per round per site (s) | 3.73 (3.71-3.76) | 3.89 (3.88-3.89) | 4.41 (4.39-4.59) | 3.95 (3.95-3.96) |
| Inside training batches (s) | 10.4 (10.1-10.5) | 9.92 (9.87-9.99) | 10.4 (9.71-10.8) | 10.1 (10-10.3) |
| Batches minus first-of-round (s) | 9.43 (9.15-9.5) | 8.55 (8.5-8.61) | 9.27 (8.61-9.6) | 8.75 (8.67-8.93) |
| First step, rounds 2+ (s, mean) | 0.0277 (0.0274-0.0277) | 0.0478 (0.0478-0.0481) | 0.0359 (0.0347-0.0361) | 0.0484 (0.0476-0.0484) |
| First step, rounds 2+ (s, sum per site) | 0.527 (0.521-0.527) | 0.908 (0.908-0.914) | 0.682 (0.659-0.687) | 0.919 (0.904-0.92) |
| Peak host RSS (GB) | 3.28 (3.21-3.3) | 2.8 (2.67-2.9) | 3.41 (3.29-3.48) | 2.77 (2.66-2.92) |
| Peak GPU alloc (MB) | 462 (457-462) | 462 (462-462) | 462 (458-462) | 462 (460-462) |
| fit() calls | 20 | 1 | 20 | 1 |
| Unique samples /4096 | 3284 | 4096 | 3273 | 4096 |
| Held-out acc | 1 | 1 | 1 | 1 |
| Held-out loss | 0.000154 (0.000135-0.000168) | 0.000142 (0.000131-0.000145) | 0.000158 (0.000116-0.000162) | 0.000148 (0.000112-0.000173) |
| Tracebacks in log | 0 | 0 | 0 | 0 |
| Sites reached end /2 | 2 | 2 | 2 | 2 |
