# topopt-mbb_60x40_50 and topopt-cantilever_60x40_50

**Claimed.** Better feasible points only:

| instance | value | listed value | largest violation |
|---|---|---|---|
| topopt-mbb_60x40_50 | 11.23639465447 | 11.67264595 | 1.9e-14 |
| topopt-cantilever_60x40_50 | 9.98281026411 | 10.33545885 | 1.4e-14 |

No bound is claimed. The root bound of `tls.py` is weaker than the listed one: 10.1824 against 10.1990 for mbb, 8.8717 against 8.8878 for cantilever (`runs/tls_b_*.log`).

**Method.** Local search on the 0/1 design (2,400 elements, at most 1,200 chosen) that swaps elements and solves the elastic equations again after each step.

## Run

    python work/topo2.py NAME                              # reads the model, writes work/NAME.pkl
    python work/tls.py NAME search 900 1                   # seconds, seed; writes work/NAME_best_1.npy
    python work/toposol.py NAME work/NAME_best_1.npy       # full point of the original model, work/sol/NAME.sol
    python work/check_point.py NAME
    python work/tls.py NAME bound 60 1                     # root bound, for comparison

`tls.py` adds a very small stiffness to empty elements during the search, so its values differ slightly from the final ones (mbb: 11.236378 in `runs/tls_s1_topopt-mbb_60x40_50.log`). The final value is computed without it by `toposol.py`.

## What is not proved

- That the points are optimal. The search stopped at its time limit.
