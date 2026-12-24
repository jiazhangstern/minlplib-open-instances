# ngone

The recorded lower bound is -0.0683951136; the listed point has value -0.0683939176 (relative gap 1.75e-05). The bound is for a continuous relaxation that holds for any number of vertices: the squared radius averaged over angle cells, one linear program, and its multipliers evaluated again in interval arithmetic (mpmath, 100 bits).

## Check

Run from this folder:

    python work/ngcert.py 160 2        # 160 cells, seed 2 for the random tests, about 50 s

Expected: `interval certificate: objective >= -0.068395113517`, and no cut violated by more than about 4e-15 at the listed point and at the random polygons. The log of this run is `checks/ngcert_160_seed2.log`; the listed point is evaluated in `checks/check_points.log`. Earlier logs: `runs/ngcert_160_s2.txt` and `runs/ngcert_320_s3.txt` (320 cells, bound -0.068395100426).

The certificate is computed again in each run, because the linear program takes less than a second. The multipliers are not stored in a file.

## Files

- `work/ngcert.py`: certificate and tests. `work/ng5.py`: the linear program (scipy, HiGHS).
- `work/ng2.py`: reads the structure from the model and writes `work/ng.json`.
- `work/ng1.py`, `ng3.py`, `ng4.py`: earlier steps and points, not needed for the check.

## Assumptions

- The argument that the relaxation is valid (convexity of the pair rows, the arithmetic-geometric mean cuts, averages over cells) was made by hand. It was tested at points, but not checked by a proof assistant.
- The model says 4|p|^2+4|q|^2-4p.q <= 1, which is not the rule "distance at most 1" from the library's description. The bound is for the model as stored.

## Versions

Python 3.12.14, numpy 2.5.5, scipy 1.18.1, pyscipopt 6.3.0 (SCIP 10.0.2, SoPlex 8.0.2), highspy 1.16.1, clarabel 0.11.1, numba 0.68.1, casadi 3.8.2, mpmath 1.4.1, networkx 3.7, pandas 3.1.2; Apple clang 21.0.0; macOS 26 on an Apple M5 Pro (18 cores). Only open-source solvers.
