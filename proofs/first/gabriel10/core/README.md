# gabriel10: closed at 238.355914 (solver)

Point 238.35591396927 (`../point_238.355914.npy`, violation 7.1e-10). No plan has a value of 238.3797 or more: with this target each of the 37 classes below is infeasible for HiGHS, with three seeds on two computers. The optimum lies in [238.355913, 238.3797], relative gap 9.98e-5. Recorded: 238.37971 (rounded up because of the solver's tolerance of 1e-6).

**Evidence: solver** (floating point), not rigorous; the best bound recomputed without a solver is still 238.818001 (`../README.md`). No earlier proof known to us.

**History.** On 27 December 2026 a bound of 238.62211 was published here; it was withdrawn on 28 December because the cuts for the first delivery were wrong (last section). Everything in this folder was computed afterwards with the corrected program and tested as described below.

## The model
Contents of a tank are written as shares of components: the 3 supplies and the 16 initial lots (known qualities). Switching off a switch with flow zero never hurts and an empty tank can be given any shares (`../README.md`), so every feasible point gives a point of the relaxation with at least the same value. The parts:

1. **Flows and modes** (`gbm.py`, `flowmodel`): all rows of the file without qualities; "a tank receives or sends" through one binary per tank and period; integer counters for the number of lots of a supply, a customer or a tank.
2. **First delivery** (`fd.py`): before a tank delivers for the first time, its initial lot must have been diluted or sent away far enough. The amounts received, sent and delivered to the other customer up to then lie in a cone; linear programming duality gives cuts `sum alpha * flow >= beta * u` (u = has delivered), also rounded to switches.
3. **Totals over time** (`static.py`): per connection the total flow F and the number of lots N (integer), contents balance of every tank in total, state at the first and at the last delivery, and the mixing rule: a tank of capacity C that sends Q in all keeps at most the part exp(-Q/C) of its initial lot (piecewise linear on the safe side). `merged.py` joins 1 to 3.
4. **Smaller model** (`core.py`): only the tanks in `TS` (8, 13 and in some classes one more) keep their schedule. The others appear with totals: flow, number of lots, contents in total. The supplies send to them in one joint flow per period (`flow <= lots`, `lots` integer); their deliveries are joined in the same way for each customer. Rows that need a variable that no longer exists are left out or weakened to totals. Leaving out rows only enlarges the set.
5. **Contents of tank 8 in every period** (`tph.py`, setting `t8:5`): if the tank sends, all components keep the same ratio `rho`; `rho` lies in one of five intervals of width 0.2 (binaries), and only `lo*C <= kept <= hi*C` is used.

## The classes
`n` = number of lots from supply 10 to tank 8, `ORD` = 9, 11, 12, 14, 5, 4, 6, 0.

- `no8`: tank 8 does not deliver.
- `z<k>n<i>`: tank 8 delivers, tank `k` is the first of `ORD` that delivers, `n = i` (`i = 3`: three or more).
- `Gn<i>`: tank 8 delivers and no tank of `ORD` does (13, 10, 3, 15, 1, 2, 7 may).

Every plan is in exactly one class. `classes.py list` prints the names, `setting()` has the model of each. `Gn1`, `Gn2` and `Gn3` use `t8:5`.

## Commands
Run `get_data.py` in the main folder first. In this folder (Python with numpy, scipy, highspy 1.16.1, pyscipopt, casadi):
```bash
export PYTHONPATH=..:../deps OMP_NUM_THREADS=1 NM=gabriel10
bash run_classes.sh 1 238.3797 7000                                        # seed, target, seconds per class; about 2.6 hours; can be stopped and started again
python owncuts.py                                                          # separate check of every cut, about 6 minutes
python walkplans.py 11 300 150 new.npz rp_scip.npz ../point_*.npy          # random feasible plans: seed, number, moves per plan, output, start plans
SEED=5 python testcuts.py new.npz                                          # these plans against every family of rows
OLDCUT=1 NOUSED=1 MAXB=0 python testcuts.py new.npz                        # control: with the old error the test must report broken checks
OLDCUT=1 python owncuts.py z0n0                                            # the same control for the separate check
```

## Runs
| run | classes infeasible | total time | file |
|---|---|---|---|
| seed 1 | 37 of 37 | 9345 s | `classes_s1.txt` |
| seed 2 | 37 of 37 | 9402 s | `classes_s2.txt` |
| seed 505, second computer | 37 of 37 | 7486 s | `second_computer/classes_s505.txt` |

Another seed is a check of the solver only, not of the model.

## Tests of the model
**Every cut, separately** (`owncuts.py`, output `second_computer/owncuts.txt`). For each of the 6,289 cuts in the 37 class models a linear program, written from the raw data without the code of `fd.py`, gives the smallest value that the left side can have at a first delivery; it is never below `beta` (smallest relative margin -3e-14). The coefficient of every single flow is recomputed as the sum over all groups that contain it; rounding and the step to totals are checked as well. None fails. With the old error put back, 324 of the 342 cuts of class `z0n0` fail.

**Random feasible plans.** `randomplans.py` (SCIP with exact contents, random prices) and `walkplans.py` (random walks, moves often exactly up to a limit) make feasible plans, each checked on the original model. `testcuts.py` compares them with (A) all first-delivery cuts of the class models in all periods and many more cuts made for the test, (B) all rows of the model of their class, with the flows fixed exactly.

| file | plans | broken checks A | broken checks B | not in the model |
|---|---|---|---|---|
| `test_1.txt` | 540 | 0 of 1,799,778 | 0 of 8,982,963 | 0 |
| `test_2.txt` | 601 | 0 of 2,300,629 | 0 of 9,846,060 | 0 |
| `test_3.txt` | 225 | 0 of 614,470 | 0 of 3,785,168 | 0 |
| `second_computer/test.txt` (250 of the plans at most three moves from the best known ones) | 350 | 0 | 0 | 0 |

Classes without any plan in tests 1 to 3: `z0n0`, `z0n1`, `z0n2`, `z4n0`, `z4n1`, `z5n1`, `z12n2`, `z11n0`, `z11n1`, `z11n2`, `z9n0`, `z9n1`, `z9n2`; for them only the cuts were tested. With the old error put back the same plans break 1,918 checks (`test_old_error.txt`).

**A target below the best plan is not proved**: `Gn1` with the target 238.30 is not called infeasible (`control_238.30.txt`: time limit after 3000 s, bound 238.436).

These tests can find errors; they do not prove that there are none.

## How the point was found
The model with contents of tank 8 gives a plan; a full schedule with the same switches is built from it and SCIP chooses the amounts with exact contents, then each lot may move by one period; repeated in neighbourhoods of the best plans. These programs are not included.

## The error that was corrected
In `fd.py` a flow can be in two groups of a cut: sent by the delivering tank, and received by a tank that later sends to it. Its coefficient must be the sum of both; the old code kept only the last one, so the cut was too strong and could remove feasible plans. Repeating the runs with another seed did not show it; random feasible plans did.
