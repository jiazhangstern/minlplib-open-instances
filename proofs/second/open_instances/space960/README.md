# space960

**Claimed.** Cost at least 6,945,000 (class "solver"). Best point 7,770,000 (1554 units of 5000), violation 4.2e-13. Relative gap 1.2e-1, so the instance is not closed.

**Method.** Exact mixed-integer model of the truss sizing problem in units of 5000, with 1 to 10 steps per member. Only three binary steps per member are kept, the rest is relaxed. HiGHS stopped at its time limit with bound 1388.780; the cost is a whole number of units, so it is at least 1389 units.

## Run

    python work/sp.py                      # reads the model, writes work/sp.npz (needed by all programs)
    python work/spm2.py 3600 THREADS 3 7   # seconds, threads, binary steps, seed; about one hour

| run | logs | bound |
|---|---|---|
| 3600 s, seed 7 | `runs/spm2_s7.log`, `runs/spm2_3_3600_7.log` | 1388.780 (recorded) |
| 2400 s, seed 0 | `runs/spm2_long.log`, `runs/spm2_3_2400.log` | 1383.382, that is 1384 units = 6,920,000 |

The bound at the time limit depends on the speed and load of the computer, so another run can give a different value.

Weaker bounds, for comparison: `work/spmilp.py` (plastic relaxation) and `work/spob.py`, `work/spobr.py` (bound tightening, `runs/spobr.log`).

## Point

    cc -O3 -ffast-math -mcpu=native -shared -fPIC -o work/spsa.so work/spsa.c
    python work/spsa.py SEED SECONDS T0 T1 START.npy [LAMBDA0]
    python work/wr_sp.py work/sp_best_43.npy     # writes work/sol/space960.sol

`work/sp_best_43.npy` is the design of the point; seeds 51 and 52 start from a design of the same cost and find nothing better. The designs from the earlier stages (cost 1560 and 1568) from which the annealing started were not kept.

## What is not proved

- The bound relies on HiGHS (floating point, default tolerances). There is no separate certificate.
- That the point is optimal.
