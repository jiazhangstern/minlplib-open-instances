# topopt-zhou-rozvany_75

Own branch and bound on the 0/1 design (100 elements, 75 chosen). For any displacement u, the compliance of a design b is at least (f'u)^2 / (sum of the element energies of b); u is improved by ascent in each node. Best design: 124.0854436801. Recorded bound: 124.0854 (relative gap 3.5e-07).

## Run

From this folder:

    clang++ -O3 -ffast-math -mcpu=native -std=c++17 -o zrbb work/zrbb.cpp
    ./zrbb 124.0854 10800 6            # target, time limit in s, threads; about 25 min
    clang++ -O3 -ffast-math -mcpu=native -std=c++17 -o zrbb2 work/zrbb2.cpp
    ./zrbb2 124.0855 5000 7 1          # last number: seed of the branching order; about 35 min

| run | log | result |
|---|---|---|
| target 124.0854 | `runs/zrbb_full2.log` | complete, 8,376,401 nodes, no design below the target ("best leaf 9999..." means none) |
| target 124.0855, seed 1 | `runs/zrbb_seed1.log` | complete, 12,011,317 nodes; the only design below the target is the stored one |
| target 124.1263 | `runs/zrbb_full.log` | finds the better design; stopped, so not a proof |

Tests: `python work/zrtest.py` (50 s, seed 5) compares the node bound with the true minimum on random cases. Log `checks/zrtest.log`: 1,458 cases, bound never above the true value (the number of cases depends on the speed of the computer). The points are evaluated in `checks/check_points.log`.

## Files

- `work/topo.py` reads the model and writes `work/zr.npz` (61 MB); `work/zrprep.py` writes the input `work/zr.txt` of the C++ programs; `work/zrpoint.py` turns a design into a model point.
- The search tree itself was not stored. The certificate is the complete run, which can be repeated.

## What is not proved

- Double precision, compiled with `-ffast-math`, no interval arithmetic. The distance between the target 124.0854 and the best design is 4.4e-05.

## Versions

Python 3.12.14, numpy 2.5.5, scipy 1.18.1, pyscipopt 6.3.0 (SCIP 10.0.2, SoPlex 8.0.2), highspy 1.16.1, clarabel 0.11.1, numba 0.68.1, casadi 3.8.2, mpmath 1.4.1, networkx 3.7, pandas 3.1.2; Apple clang 21.0.0; macOS 26 on an Apple M5 Pro (18 cores). Only open-source solvers.
