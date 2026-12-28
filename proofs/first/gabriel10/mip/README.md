# gabriel10: integer model, bound 238.6222 (solver)

The relaxation of `../README.md` gives 238.818001 rigorously. This folder adds integrality; the result rests on HiGHS (floating point, two seeds) and is not rigorous.

## The model
The parts are those of `../../gabriel09/README.md`: flows and modes with integer lot counters (`gbm.py`), cuts for the state of a tank at its first delivery (`fd.py`), totals over time per connection with integer numbers of lots, balances of the contents and the mixing rule (`static.py`), all joined in `merged.py`. `cell.py` solves it; with `RELAXB=1` only the numbers of lots and the switches of the totals stay integer, the switches per period are relaxed. Every feasible point gives a point of this model with at least the same value.

## Runs (one thread each)
```bash
export PYTHONPATH=../deps:.. OMP_NUM_THREADS=1 NM=gabriel10 RELAXB=1
```
```bash
python cell.py ra8 3500 1 1 all - 8 238.2438                                   # tank 8 delivers: optimum 238.62, bound 238.622109 (seed 1)
```
```bash
python cell.py ra8b 3500 2 1 all - 8 238.2438                                  # the same, seed 2: bound 238.621132
```
```bash
python cell.py rno8 2500 1 1 0,1,2,3,4,5,6,7,9,10,11,12,13,14,15 - - 238.2438  # tank 8 does not deliver: optimum 238.26, bound 238.261045 (seed 1)
```
```bash
python cell.py rno8b 3500 2 1 0,1,2,3,4,5,6,7,9,10,11,12,13,14,15 - - 238.2438 # the same, seed 2: bound 238.357891 at the time limit
```
Recorded: 238.62211, the largest of the four. A third seed (77) on another computer gave 238.621036 and 238.260000 (`second_computer_*.txt`). The outputs are in `runs.txt`, the logs in `log_*.txt`. Arguments of `cell.py`: tag, seconds, seed, threads, tanks that may deliver, tanks with contents over time (`-`: none), tanks that must deliver, target (rows `objective >= target`; a bound below it means that the class is empty).

## Smaller classes (seed 1 only, not used for the recorded bound)
A closed instance needs a bound of 238.3322 (= 238.308362 * 1.0001).

- **Tank 8 does not deliver: every class is infeasible for 238.2438.** Only tank 13: also with a second program (`loop2.py`, 431 s). Tank 13 with others: classes 0, 1, 2, 4, 10, 15 below; tanks 3, 5, 6, 7, 9, 11, 12, 14 are excluded by the totals alone.
- **Tank 8 delivers.** Together with 9, 11, 12, 14 or 5: infeasible. Tanks 8 and 13 only: optimum of the time model without contents 238.39 (bound 238.392368). With 0, 1, 2, 3, 4, 6, 7, 10 or 15 as well: 238.33 to 238.64 with relaxed periods.
- The plans found for tanks 8 and 13 near 238.3 break the limits of tank 8 by .02 to .07 in the exact contents; repaired with SCIP they give at most 238.217. A later model with exact contents (`phase.py`) gives 238.308362.

## Checks
- `chk3.py`, `merged.py 8,13 8,13`: the known points lie in the model with their values. `pts.py 6` (`points.txt`): the same for two other plans with 7 deliveries from tanks.
- HiGHS once called a feasible model infeasible when all variables were fixed within 1e-7 (its presolve); without presolve the answer was right. This is why the classes above are only reported, not recorded.
