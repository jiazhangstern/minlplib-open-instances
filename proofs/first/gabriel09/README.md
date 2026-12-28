# gabriel09 (max): bound 131.335226 (solver), point 117.231948

Not closed: gap 12.0 %. Published values: point 117.1969481, bound 133.9701046. No earlier proof known to us. The bound rests on HiGHS (floating point, evidence class S); it is not rigorous.

## The model in words
12 blend tanks over 4 periods, 3 supplies, 2 customers, 6 qualities. Every flow has a switch (binary with a cost), a tank may not receive and send in the same period, a delivery needs qualities within limits.

## The relaxation (`gbm.py`, `fd.py`, `static.py`, `merged.py`)
Contents of a tank are written as shares of *components*: the supplies and the initial lots (known qualities). Turning off a switch with flow zero never hurts, and a tank without content can be given any shares, so every feasible point gives a point of the relaxation with at least the same value (the arguments with their file checks are in `../gabriel10/README.md`; `facts10.py gabriel09` there runs the same checks).

1. **Flows and modes** (`flowmodel`): all rows of the file without qualities; the pairs "receives / sends" of a tank through one binary per tank and period; integer counters for the number of lots of a supply, a customer or a tank (sums of switches, with the lower bounds that follow from the inventories).
2. **Contents** (`addcomp`): shares p, component flows with envelopes, balance per component, quality limits as `sum v_i p_i <= M (1 - switch)` and `sum v_i g_i <= 0`. If a tank receives nothing in a period, its shares stay the same.
3. **First delivery** (`fd.py`): before a tank delivers for the first time, its initial lot must have been diluted or sent away far enough. The amounts received, sent and delivered to the other customer up to then lie in a cone; linear programming duality gives cuts `sum alpha * flow >= beta * u` (u = has delivered), also rounded to switches.
4. **Totals over time** (`static.py`): per connection the total flow F and the number of lots N (integer), contents balance of every tank in total, state at the first and at the last delivery, and the mixing rule: a tank of capacity C that sends Q in all keeps at most the part exp(-Q/C) of its initial lot (piecewise linear with binaries on the safe side). `merged.py` joins 1 to 4.

## Runs
```bash
export PYTHONPATH=../gabriel10/deps OMP_NUM_THREADS=1 NM=gabriel09
```
```bash
COMP=0,1,2,3,4,5,6,7,8,9,10,11 python loop2.py g9 3500 1700 1 1 all      # seed 1, parts 1-3: bound 131.194726 after 1700 s (run_seed1.txt, log_seed1.txt)
```
```bash
ALLT=1 python cell.py g9m 3500 2 1 all 0,1,2,3,4,5,6,7,8,9,10,11 - -     # seed 2, parts 1-4: bound 131.335226 after 3500 s (run_seed2.txt, log_seed2.txt)
```
Recorded: the weaker of the two. A third run on another computer (seed 77, 9000 s) reached 131.092423 (`second_computer.txt`). Longer runs still improve it slowly.

## Checks
- `chk3.py`: the best point lies in part 4 with its true value. `pts09.py 6` (`points.txt`): six feasible plans with 5 or 6 deliveries from tanks (violation at most 4e-9) lie in the whole model with their true values. `rnd09.py 4`: the same for random plans without tank deliveries. So a target at or below the best point can never be "proved".
- The cuts of part 3 are tested against the best point while they are made (no warning in the logs).

## The point
`repair.py 60 1 1 best_gabriel09.npy`: SCIP with exact contents on the connections of the published plan, moved by at most one period: 117.231948 (violation 2.2e-9). A large neighbourhood search (`lns.py`, 100 minutes, 80 rounds) found nothing better.
