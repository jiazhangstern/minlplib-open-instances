# gabriel09 (max): bound 131.408624 (solver), point 117.231948

Not closed: gap 12.1 %. Published values: point 117.1969481, bound 133.9701046. No earlier proof known to us. The bound rests on HiGHS (floating point); it is not rigorous.

A bound of 131.335227 was published here on 27 December 2026 and withdrawn on 28 December: the cuts for the first delivery had an error (a flow in two groups of a cut kept only one of its two coefficients). This folder has the corrected programs; the bound was computed again.

## The model in words
12 blend tanks over 4 periods, 3 supplies, 2 customers, 6 qualities. Every flow has a switch (binary with a cost), a tank may not receive and send in the same period, a delivery needs qualities within limits.

## The relaxation (`gbm.py`, `fd.py`, `static.py`, `merged.py`)
Contents of a tank are written as shares of *components*: the supplies and the initial lots (known qualities). Turning off a switch with flow zero never hurts, and a tank without content can be given any shares, so every feasible point gives a point of the relaxation with at least the same value (the arguments with their file checks are in `../gabriel10/README.md`; `facts10.py gabriel09` there runs the same checks).

1. **Flows and modes** (`flowmodel`): all rows of the file without qualities; the pairs "receives / sends" of a tank through one binary per tank and period; integer counters for the number of lots of a supply, a customer or a tank (sums of switches, with the lower bounds that follow from the inventories).
2. **Contents** (`addcomp`): shares p, component flows with envelopes, balance per component, quality limits as `sum v_i p_i <= M (1 - switch)` and `sum v_i g_i <= 0`. If a tank receives nothing in a period, its shares stay the same.
3. **First delivery** (`fd.py`): before a tank delivers for the first time, its initial lot must have been diluted or sent away far enough. The amounts received, sent and delivered to the other customer up to then lie in a cone; linear programming duality gives cuts `sum alpha * flow >= beta * u` (u = has delivered), also rounded to switches.
4. **Totals over time** (`static.py`): per connection the total flow F and the number of lots N (integer), contents balance of every tank in total, state at the first and at the last delivery, and the mixing rule: a tank of capacity C that sends Q in all keeps at most the part exp(-Q/C) of its initial lot (piecewise linear with binaries on the safe side). `merged.py` joins 1 to 4.

## Runs
Run `get_data.py` in the main folder first. In this folder (Python with numpy, scipy, highspy 1.16.1, pyscipopt, casadi):
```bash
export PYTHONPATH=deps OMP_NUM_THREADS=1 NM=gabriel09
ALLT=1 python cell.py g9n 3500 1 1 all 0,1,2,3,4,5,6,7,8,9,10,11 - -     # tag, seconds, seed
python owncuts.py                                                        # separate check of every cut
```
| seed | bound at the time limit |
|---|---|
| 1 | 131.408623 (recorded, rounded up) |
| 2 | 131.375881 |
| 909, second computer, stopped after 3000 s | 131.375523 |

## Checks
- **Every cut, separately** (`owncuts.py`, `second_computer/owncuts.txt`): for each of the 63 cuts a linear program, written from the raw data without the code of `fd.py`, gives the smallest value of the left side at a first delivery, and all coefficients are computed again; none fails. With the old error put back 48 of 72 fail (`owncuts_old_error.txt`).
- **Random feasible plans** (`test/`): 475 plans (from SCIP and random walks, checked on the original model) against all cuts and all rows of the model: none broken (`test_1.txt`); with the old error 1226 broken checks (`test_old_error.txt`). In `test/`, with `WORKDIR=$PWD PYTHONPATH=..:../deps NM=gabriel09`: `python walkplans.py 7 300 100 new.npz rp_1.npz rp_2.npz`, `python testcuts.py new.npz`.
- A second seed checks the solver only, not the model.

## The point
SCIP with exact contents on the connections of the published plan, moved by at most one period: 117.231948 (violation 2.2e-9; `best_gabriel09.npy`, `solutions/points/gabriel09.sol`).
