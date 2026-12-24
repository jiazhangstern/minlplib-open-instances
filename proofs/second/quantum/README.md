# quantum

The model as stored has no minimum. The objective contains Gamma(2 - 0.5/x3), which has a pole at x3 = 0.25, inside the bounds. For x3 just below 0.25 and x2 = 10 the objective goes to minus infinity.

## Check

Run from this folder:

    python work/quantum.py         # less than 1 s: values near the pole, 60 digits
    python work/quantum2.py        # about 10 s: the regular branch x3 > 0.25

Expected: the first program prints -5157.7 at x3 = 0.24 and values down to -1.4e18. The second prints a minimum on the regular branch of at least 0.804894882 (2,501 boxes) and `box-bound tests violated: 0 of 3000`; the listed value is 0.804902929. Logs: `checks/quantum.log`, `checks/quantum2.log`. No solver is used; the random tests use seed 1.

## Assumptions

- That there is no minimum follows from the pole of the Gamma function, so it is a mathematical fact. The program only shows values.
- The result for the regular branch uses 30-digit arithmetic without interval bounds.
- There is no .nl file for this instance in the library, so the formula in `work/quantum.py` was copied by hand from `data/minlplib/x_gms/quantum.gms`, which is included. The formula gives the listed value at the listed point.

## Versions

Python 3.12.14, numpy 2.5.5, scipy 1.18.1, pyscipopt 6.3.0 (SCIP 10.0.2, SoPlex 8.0.2), highspy 1.16.1, clarabel 0.11.1, numba 0.68.1, casadi 3.8.2, mpmath 1.4.1, networkx 3.7, pandas 3.1.2; Apple clang 21.0.0; macOS 26 on an Apple M5 Pro (18 cores). Only open-source solvers.
