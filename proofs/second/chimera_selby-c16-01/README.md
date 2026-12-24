# chimera_selby-c16-01

Proved optimal: maximum 746.4, the listed value. The Chimera lattice (16 x 16 cells) is split into 13 overlapping strips of 4 columns. The couplings are divided between the strips in whole numbers (scale 2048), and each strip is minimised exactly. The sum gives energy >= -14961.917. All energies are even whole numbers, so the energy is at least -14960, which is the listed point.

## Check

From this folder:

    clang -O3 -mcpu=native -shared -o work/strip.so work/strip.c
    python work/c16_check.py           # about 10 s

Expected: `split sums exactly`, `strip minima equal True`, `bound -14961.9169921875`, `integer bound with parity -14960 objective <= 746.4`, `brute force agreement 12 of 12`, `PROVED`. Log: `checks/c16_check.log`. The strip minima are computed twice, by the C program and by a separate numpy program (`prior/scripts/c16_verify.py`) with a different order of elimination.

## Files

- Certificate: `results/chimera/chimera_selby-c16-01.split.npz` (the couplings of each strip) and `work/c16_th_4_1.npz` (multipliers).
- How the multipliers were found: `python work/stripdual.py 4 1 SECONDS THREADS` (strip width 4, step 1). Log `runs/strip41.log`; it stopped after 569 iterations. `runs/strip43.log` is a weaker split.
- `work/chem.py` finds the lattice in the model and writes `work/c16.npz`.

For this folder, the last lines of `c16_check.py`, which wrote into my result list, were replaced by a printed result.

## Assumptions

None beyond the model reader. All arithmetic is in whole numbers.

## Versions

Python 3.12.14, numpy 2.5.5, scipy 1.18.1, pyscipopt 6.3.0 (SCIP 10.0.2, SoPlex 8.0.2), highspy 1.16.1, clarabel 0.11.1, numba 0.68.1, casadi 3.8.2, mpmath 1.4.1, networkx 3.7, pandas 3.1.2; Apple clang 21.0.0; macOS 26 on an Apple M5 Pro (18 cores). Only open-source solvers.
