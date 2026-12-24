# Programs for improved instances that are still open

One folder per instance (the two 60x40 topology models share one). None of these instances is closed: the distance between the proved bound and the best point is above 1e-4 in every case.

| folder | bound | kind of evidence | best point | gap |
|---|---|---|---|---|
| `elec200` | 18436.434149 | numeric proof (floating point with error allowances) | 18438.842717530 | 1.31e-4 |
| `telecomsp_nor_sun` | 172021.542 | exact integer arithmetic | 173601.2 | 9.2e-3 |
| `space960` | 6,945,000 | solver (HiGHS, stopped by its time limit) | 7,770,000 | 1.2e-1 |
| `gabriel09` (maximize) | 133.39205599 | solver (SCIP, stopped by its time limit) | listed point 117.1969481 (not improved) | 1.4e-1 |
| `glider400` | none | - | -3919914.5621893 | - |
| `topopt_60x40_50`, mbb | none better than the listed one | - | 11.23639465447 | - |
| `topopt_60x40_50`, cantilever | none better than the listed one | - | 9.98281026411 | - |

## Models

The library models are not included. Download the `.nl`, `.col`, `.row` files and the point files (`.sol`) of an instance from https://www.minlplib.org and place them inside the folder of that instance:

    data/minlplib/x_nl/minlplib/nl/NAME.nl    (also NAME.col, NAME.row)
    data/minlplib/x_sol/minlplib/sol/NAME.p1.sol, NAME.p2.sol, ...

Data that the programs extract from a model (for example `work/tel.txt`, `work/sp.npz`) are not included either; each README names the program that writes them.

## Common parts

Run every command from inside the instance folder. `nl.py` is a reader and evaluator for `.nl` files. `python work/check_point.py NAME` evaluates the listed points and the stored point on the original model. `results/NAME.json` is the record (bound, point, evidence, checks); `work/sol/NAME.sol` is the point. Entries of a `.sol` file that are not listed are zero.

In the logs, times depend on the load of the computer; it was shared by many runs.

## Versions

Python 3.12.14, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, pyscipopt 6.3.0 (SCIP 10.0.2, SoPlex 8.0.2), highspy 1.16.1, numba 0.68.1, casadi 3.8.2 (with Ipopt), mpmath 1.4.1; Apple clang 21.0.0; macOS 26 on an Apple M5 Pro (18 cores). `elec200/work/gslack.py`, used only in the search, also needs a graphics library (see its first lines). Only open-source solvers.
