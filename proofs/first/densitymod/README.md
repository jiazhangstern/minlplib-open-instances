# densitymod: lower bound 0.045 (class: floating point), best point 0.0609098307

**Not closed.** The library lists the lower bound 0.

## Argument
1. The model is `min w * sum_i |F_i - |x_i||` with 105 reflections and `x = C y`, where y are 23,424 binaries (384 positions times 61 atoms, at most one atom per position and one position per atom). The atoms are of three kinds only: weights .75 (53 atoms), .875 (1) and 1 (7). `reduce.py` checks every row of the model and writes the reduced data `dm.bin`.
2. So x = B rho, where rho_p is 0, .75, .875 or 1, and rho = .75 a + .125 b + .125 c with 0/1 vectors a (occupied), b (weight at least .875), c (weight 1) whose sums are at most 61, 8 and 7. They are relaxed to [0,1].
3. The tree branches on the sign of x_i. With the sign s fixed the term is |F_i - s x_i|, which is convex. With the sign open, max(0, |x_i| - F_i) is a convex lower bound.
4. For any multipliers y with |y_i| <= w the bound of a node is sum_i min(y_i lo_i, y_i hi_i) - max_rho sum_p (B'y)_p rho_p, with [lo,hi] = [-F,F], [F,F] or [-F,-F]. The maximum is a sum over the largest entries, so the bound is evaluated directly (`cert.cpp`, compiled without fast-math, 1e-10 taken off for rounding). A node is cut only if this value reaches the target. The LP code (`lp.h`, a dual simplex method) only proposes multipliers.
5. The tree is complete: number of cut leaves = number of nodes + 1.

## Commands
Python with numpy and pandas; `get_data.py` in the main folder fetches the models.

    python reduce.py dm.bin
    bash mk.sh tree                     # processor with AVX-512
    bash mk.sh tree portable            # any other processor
    ./tree run h045 .045 1 30000 1 6 2   # name, target, threads, tasks, three branching settings; finished tasks are in h045.log, a new start continues

`logs/t045.out`: first computer, 6,094,371 nodes and 6,094,372 cut leaves, 203,124 nodes branched on positions; `logs/t045_order1.out`: the same bound with another branching order, 13,037,317 nodes and 13,037,318 cut leaves. `logs/second_machine/h045.out`: second computer, 6,094,370 nodes and 6,094,371 cut leaves, about four hours on one thread of a busy machine, with plain loops instead of AVX-512 and **another program for the bound** (`portable/mycert.cpp`).

The earlier bound 0.04 (`./tree run h040 .04 1 20000 1 1 2`): `logs/t040.out`: first computer, 2,887,302 nodes and 2,887,303 cut leaves. `logs/second_machine/h040.out`: second computer, 2,896,357 nodes and 2,896,358 cut leaves, about 100 minutes on one thread, with plain loops instead of AVX-512 and **another program for the bound** (`portable/mycert.cpp`). The trees differ slightly because the multipliers do. The earlier bound 0.03 (`./tree run h030 .03 1 1500 1 1 2`, 680,460 cut leaves, a quarter of an hour) was proved in the same way on both computers and once more with another branching order (`logs/t030_order1.out`).

## Checks
- `sound.cpp` (`logs/sound.txt`): for real configurations the bound of nodes that contain them never exceeds the true misfit. Paths to the best point are never cut with a target above its value (0.0610) and always with one below it (0.0608).
- `tcheck.py`: the values of 80 random nodes agree with HiGHS to 5e-14.
