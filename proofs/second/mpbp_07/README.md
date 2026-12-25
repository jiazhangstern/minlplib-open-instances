# mpbp_07

Multiperiod blending, maximize. **Best point 3631.484912, bound 3631.6483, relative gap 4.5e-05.** That is within the limit of 1e-4.

The evidence is a **solver claim**: SCIP 10.0.2 on a reformulation, at its usual tolerances (feasibility 1e-6). It is not an exact proof.

**Published before:** Ovalle, Bhatia, Laird and Grossmann (2026, doi 10.1021/acs.iecr.5c02853) print the bound 3632.4167 and the value 3631.485 for this instance, a gap of 2.6e-4. Our point has the same value. Our bound is a little tighter.

## What was done

The model was rewritten by source commodities (`work/mpc.py`) and split into 615 parts by numbers of transfers, fillings and deliveries. Every part was solved **twice**, with different random seeds. In both runs all nonlinear equations and quality limits were widened by 1e-3.

Widening gives a relaxation, so the bounds stay valid. It is there for a reason: on this instance SCIP 10.0.2 once reported "infeasible" for a part that contains a verified point (without widening, 1 of 16 random seeds; files in `../mpbp/runs/false_infeasible/`).

    runs/wide_07_seeds7001 seeds 7001 + part number | {'infeasible': 599, 'duallimit': 16} | largest bound 3631.6478 | solver time 56.3 h | ['python 3.12.14, pyscipopt 6.3.0, SCIP 10.0, numpy 2.5.5, Darwin arm64']
    runs/wide_07_seeds8001 seeds 8001 + part number | {'infeasible': 599, 'duallimit': 16} | largest bound 3631.6483 | solver time 66.7 h | ['python 3.12.14, pyscipopt 6.3.0, SCIP 10.0, numpy 2.5.5, Darwin arm64']
    parts 615 problems 0 []

- "infeasible": the part holds nothing better than best - 0.00005 best = 3631.3033.
- "duallimit": SCIP stopped because its bound was within 4.5e-5 of the best point.
- The bound is the largest over all parts: 3631.6478 in the first run, 3631.6483 in the second. The recorded bound is the larger of the two.
- Part 585 of the second run reached its time limit of 7200 s with the bound 3631.6551 (gap 4.7e-05); it was repeated with the same seed and options and a limit of 21600 s and ended there with "duallimit" after 6535 s (the limits count elapsed time, which depends on the load of the computer). The first log is kept as `runs/wide_07_seeds8001/limit_part_585.log` and is not used for the bound.

An earlier run without widening solved only 598 of the 615 parts. It is not used and not included.

## Check the stored logs (seconds)

The library model is not included. Put `mpbp_07.nl` and `mpbp_07.col` from minlplib.org into `data/minlplib/x_nl/minlplib/nl/`. Then, from this folder:

    python work/covbox.py 07 'runs/wide_07_seeds7001/part_*.log'
    python work/covbox.py 07 'runs/wide_07_seeds8001/part_*.log'
    python work/rows2.py 07 runs/wide_07_seeds7001 7001 runs/wide_07_seeds8001 8001
    python work/ptpart.py 07 runs/wide_07_seeds7001 runs/wide_07_seeds8001
    python work/check_point.py mpbp_07

1. `covbox.py` checks that every split replaces a part by parts that cover its whole range, and takes each bound from the log with exactly that box. Expected: the bounds above and "every split is a complete partition".
2. `rows2.py` compares every log with the partition file: box, options, widening, seed, final result. Expected: `problems 0`.
3. `ptpart.py` is a control. It finds the part that contains the best point and shows what both runs said about it. Expected: part 595, `duallimit` in both runs, with bounds above 3631.4849. The answer "infeasible" there would be false.
4. `check_point.py` evaluates the point on the original model. Expected: 3631.484912, violation 4.2e-10.

The stored output is in `checks.log`.

## Solve everything again

    python work/run_partition.py partitions/mpbp_07.json 8 9001 runs/again

This solves 8 parts at a time with seeds 9001 + part number and then runs the coverage check. A complete run took 56 hours of solver time, one thread per part. One part alone, for example part 0 (a few seconds):

    python work/mpc.py mpbp_07 7200 7001 np sh cum par:propagating/obbt/freq=-1 par:separating/rlt/freq=-1 th=0.001 dl=4.5e-5 fix=T:50:50,SE3:0:15 v

## What the bound rests on (argued by hand, not machine-checked)

1. **Reformulation by source.** The flows are split by supply. The quality limits then become linear, and the only products left are share x flow.
2. **Earlier-transfer rule** (option `sh`). If a transfer from tank b in period t could take place in period t-1 at the same cost, some optimal plan does so. The rule is applied only when costs, limits and capacities of the two periods are equal and the customer has no positive minimum in t. Moving a transfer lowers the sum of the periods, so the process ends.
3. **Late transfers.** Arcs into a tank from which no customer can be reached any more are left out; the program checks that they earn nothing.
4. **SCIP's floating-point branch and bound.** The widened equations guard against errors of the size of its tolerances, not against every error.

Details on points 1 to 3, and tests of the reformulation, are in `../mpbp/README.md`.

## Files

- `partitions/mpbp_07.json`: the 615 parts. `runs/treebox_07.json`: the split tree. T = number of transfers, S = fillings from supplies, D = deliveries, `SEk` / `BEk` / `DEk` = fillings / transfers between tanks / deliveries up to period k.
- `runs/wide_07_seeds7001/`, `runs/wide_07_seeds8001/`: the full solver logs with version, seed, limits, tolerances and all changed parameters.
- `work/mpc.py`: the model. `mpb.py`, `mpm.py`, `mp.py`, `mps.py`, `pol.py`, `runinfo.py`: helpers. `work/grid_box.py`: the program that made the split. `work/canon.py`: moves the transfers of a point by rule 2.
- `work/sol/mpbp_07.sol`: the best point.

Versions: Python 3.12.14, numpy 2.5.5, scipy 1.18.1, pyscipopt 6.3.0 (SCIP 10.0.2, SoPlex 8.0.2); macOS 26 on an Apple M5 Pro (18 cores). Only open-source solvers.
