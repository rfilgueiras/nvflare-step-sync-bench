# Quality: final global model on the test set

Mean (min-max) over repeats.

| Variant | Description | runs | acc | macro-F1 | loss | unique samples site-1 / site-2 | job wall (s) |
|---|---|---|---|---|---|---|---|
| A | fit per round, shuffle on | 2 | 0.678 (0.676-0.681) | 0.476 (0.474-0.478) | 0.976 (0.969-0.983) | 5831 of 6702 / 4282 of 4479 (first run) | 160 (160-160) |
| A0 | fit per round, restore_state=False, shuffle on | 2 | 0.677 (0.673-0.681) | 0.479 (0.478-0.480) | 0.967 (0.958-0.977) | 5831 of 6702 / 4282 of 4479 (first run) | 160 (160-160) |
| B | step mode, shuffle on | 2 | 0.688 (0.682-0.693) | 0.484 (0.477-0.492) | 0.957 (0.945-0.968) | 6702 of 6702 / 4479 of 4479 (first run) | 161 (160-161) |
| A-once | fit per round, shuffled once | 2 | 0.672 (0.669-0.675) | 0.490 (0.487-0.493) | 1.049 (1.046-1.052) | 800 of 6702 / 800 of 4479 (first run) | 160 (160-160) |
| B-once | step mode, shuffled once | 2 | 0.680 (0.679-0.682) | 0.474 (0.472-0.476) | 0.967 (0.965-0.969) | 6702 of 6702 / 4479 of 4479 (first run) | 160 (160-160) |
| A-sorted | fit per round, sorted by class | 2 | 0.260 (0.260-0.260) | 0.079 (0.079-0.079) | 3.527 (3.508-3.545) | 800 of 6702 / 800 of 4479 (first run) | 161 (160-161) |
| B-sorted | step mode, sorted by class | 2 | 0.291 | 0.045 | 2.295 (2.265-2.326) | 6702 of 6702 / 4479 of 4479 (first run) | 161 (160-162) |
| central | central baseline, all data, shuffle on | 2 | 0.728 (0.725-0.730) | 0.549 (0.544-0.555) | 0.827 (0.820-0.833) | - (first run) | 149 (149-149) |
