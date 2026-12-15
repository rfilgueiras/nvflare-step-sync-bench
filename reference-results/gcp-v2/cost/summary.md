# Cost: fit per round (A) vs step mode (B)

Median (min-max) over repeats; per-site rows pool both sites.

| | A-w0: fit per round, num_workers=0 | B-w0: step mode, num_workers=0 | A-w8: fit per round, num_workers=8 | B-w8: step mode, num_workers=8 |
|---|---|---|---|---|
| Job wall time (s) | 117 (112-123) | 114 (110-115) | 142 (141-142) | 113 (112-117) |
| Per round per site (s) | 4.09 (3.79-4.12) | 3.98 (3.73-4) | 5.34 (5.29-5.36) | 3.88 (3.83-4.12) |
| Inside training batches (s) | 10.4 (10.2-10.8) | 61.6 (59.2-62.2) | 10.5 (10.4-10.6) | 59.7 (59-62.2) |
| Batches minus first-of-round (s) | 9.25 (9.03-9.74) | 9.14 (8.85-9.9) | 9.35 (9.2-9.4) | 9.57 (9.22-9.77) |
| DataLoader startup / epoch (s, mean) | 0.00124 (0.00118-0.00146) | 0.00249 (0.00243-0.00257) | 0.462 (0.433-0.464) | 0.184 (0.181-0.19) |
| DataLoader startup total / site (s) | 0.0248 (0.0236-0.0292) | 0.00497 (0.00487-0.00514) | 9.24 (8.66-9.29) | 0.367 (0.362-0.379) |
| First step, rounds 2+ (s, mean) | 0.0287 (0.028-0.0287) | 2.75 (2.58-2.76) | 0.0375 (0.0372-0.0378) | 2.6 (2.58-2.76) |
| First step, rounds 2+ (s, sum per site) | 0.545 (0.531-0.546) | 52.2 (49.1-52.5) | 0.712 (0.707-0.717) | 49.5 (49.1-52.4) |
| Peak host RSS (GB) | 3.23 (3.14-3.3) | 2.75 (2.68-2.77) | 3.4 (3.25-3.42) | 2.82 (2.73-2.87) |
| Peak GPU alloc (MB) | 460 (457-462) | 462 (460-462) | 458 (457-462) | 462 (460-462) |
| fit() calls | 20 | 1 | 20 | 1 |
| Unique samples /4096 | 3284 | 4096 | 3273 | 4096 |
| Held-out acc | 1 | 1 | 1 | 1 |
| Held-out loss | 0.000151 (0.000148-0.000152) | 0.000155 (0.000149-0.000162) | 0.000152 (0.000151-0.000179) | 0.000146 (0.000143-0.000162) |
| Tracebacks in log | 0 | 0 | 0 | 0 |
| Sites reached end /2 | 2 | 2 | 2 | 2 |
