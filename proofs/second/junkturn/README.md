# junkturn

The model as stored has no feasible point. The 80,000 quaternion rows are implicit steps, prev = (I-A) new, with A skew-symmetric, so the norm cannot grow. The fixed start has squared norm 1; the fixed end has squared norm 10000073949/10^10 > 1.

## Check

Run from this folder:

    python work/junkproof.py        # about 15 s

Expected: `all steps skew-symmetric`, `end > start: True`, `INFEASIBLE`, and `any point must violate some row by at least 9.2436e-11`. Log: `checks/junkproof.log`. The program reads the coefficients from the .nl file and works with fractions, so there is no rounding, solver, seed or tolerance. The certificate is the argument itself; no separate file is needed.

## Assumptions

None beyond the model reader `nl.py`. The listed points have violations between 1.8e-9 and 4.4e-7 (`checks/check_points.log`), so a solver with the usual tolerance 1e-6 accepts them. The cause is the end attitude, which is rounded to 5 decimals.

## Versions

Python 3.12.14, numpy 2.5.5, scipy 1.18.1, pyscipopt 6.3.0 (SCIP 10.0.2, SoPlex 8.0.2), highspy 1.16.1, clarabel 0.11.1, numba 0.68.1, casadi 3.8.2, mpmath 1.4.1, networkx 3.7, pandas 3.1.2; Apple clang 21.0.0; macOS 26 on an Apple M5 Pro (18 cores). Only open-source solvers.
