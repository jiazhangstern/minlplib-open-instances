# gabriel09 (maximize)

**Claimed.** Value at most 133.39205599 (class "solver"). The listed point 117.1969481 was not improved. Relative gap 1.4e-1, so the instance is not closed.

**Method.** Component reformulation: flows are split by source and initial lot, so compositions are linear. SCIP 10 was stopped by its time limit at the root node.

## Run

    python work/gabm.py gabriel09 1200 11     # seconds, seed

| run | log | bound |
|---|---|---|
| 1200 s, seed 11 | `runs/gab09_s11.log` | 133.39205599 (recorded) |
| 900 s, seed 5 | `runs/gab09_s5.log` | 133.43605519 |

The program first writes the listed point into the reformulation (`feasible in my model True`). The bound at the time limit depends on the speed and load of the computer; it is poor at first (1066.6 after 60 s in a test on a busy computer), so shorter runs do not show the recorded value.

`work/gab.py` reads the model. `work/gabl.py NAME SECONDS SEED SUB K` is a neighbourhood search on the reformulation; it found no better point (`runs/lns_gabriel09.log`).

## What is not proved

- The bound relies on SCIP (floating point, feasibility tolerance 1e-6). There is no separate certificate.
- That the reformulation is equivalent to the original model is argued from its construction and tested on the listed point only.
