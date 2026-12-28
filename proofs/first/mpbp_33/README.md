# mpbp_33: upper bound 7995.46 (class: solver), point 7994.682306

**Closed** within 1e-4: relative gap 9.73e-05. Earlier bound of this project: 8040. No earlier proof known to us.

The point (`solutions/points/mpbp_33.sol`, violation 5.7e-14 with `violation()`) has the value 7994.682305960665, so a bound up to 7995.4817 closes the case. The proof uses the target 7995.45.

## Relaxation (`programs/lean.py`)

A linear mixed-integer model. There are two sources and one binding limit, L = 0.45977, on the share of source 0 for customer 9.
- One on/off variable and one amount per transfer; supplies, demands, capacities, minimum and maximum transfer sizes; no filling and delivering of a tank in the same period.
- State of a tank: amount I and credit s = L*I - (amount of source 0). A filling changes both exactly. A delivery f from content of share q takes the credit (L - q)*f with it. This product is only bounded from below: by a linear envelope and, for every threshold V, by (L - V)*f if the share is at most V (on/off variable "share is at least V", which can change only when the tank is filled; option `mc` adds the matching envelope with the credit).
- The periods after the last supply (13) are one end stage: each tank gives amounts to customers, every late period with a minimum delivery costs one transfer (16 in all).
- A delivery that could take place one period earlier at equal cost does so (every plan can be changed into such a plan without loss).
- Rows with the credit are widened by 1e-5, ten times the solver's tolerance.

Every feasible plan, shifted by the last rule, is feasible here with at least its objective value.

## Split and proof (`programs/pgrid.py`)

1. **Pairs.** T = number of transfers up to period 13, S = number of transfers from sources among them. T <= 32, 33, ..., 41, >= 42 times S <= 27, 28, ..., 34, >= 35: 99 pairs that cover everything.
2. **Delivery patterns of tank 4.** For every pair, the periods 1 to 13 are decided one after the other: tank 4 makes a delivery (then it cannot be filled in this period) or none. A beginning whose plain linear bound is below 7995.44 is closed.
3. **Integer models.** Patterns with a common beginning are solved together. A group that does not finish in time is split, a single pattern that does not finish is split by the patterns of tank 3. Thresholds 0.42 and 0.459; if a relaxed plan above the target is found, 0.42, 0.45, 0.456 and 0.4595.
4. **Target** (`programs/escape.py`). An extra on/off variable allows the empty plan with the value 7995.45. HiGHS 1.16.1 (one thread, absolute gap 0.01) starts from it, so it cuts everything below. "Cutoff" means: the solver's proven bound is at most 7995.47, nothing better exists in this group.

`programs/covpg.py` checks the proof from the state file alone: the pairs cover everything once, the closed beginnings and patterns form complete binary trees, every pattern lies in a proved group.

`programs/brute.py` is a second, simpler check, independent of `covpg.py`: for all 99 pairs and each of the 8192 sets of delivery periods it looks up the evidence (`logs/cov_pg_33_brute.txt`: 811008 cases, none without evidence, in both passes; the pattern listings of the two passes are identical).

| | first pass (G) | second pass (H) |
|---|---|---|
| random seeds | 1 to 2649 | 500000 to 502252 |
| patterns / solved groups | 16150 / 2633 | 16235 / 2256 |
| closed beginnings | 41195 | 41456 |
| processor hours | 25.7 | 17.3 |
| bound | 7995.4600 | 7995.4600 |

Outputs: `logs/cov_pg_33_G.txt`, `logs/cov_pg_33_H.txt`; states: `state/`.

## How to repeat
Run `get_data.py` in the main folder first. In this folder (Python with numpy, scipy, casadi, highspy 1.16.1, pyscipopt, pandas):

    mkdir -p runs work/sol; cp ../../../solutions/points/mpbp_33.sol work/sol/
    xz -dc state/pg_33_G.jsonl.xz > runs/pg_33_G.jsonl; xz -dc state/pg_33_H.jsonl.xz > runs/pg_33_H.jsonl
    python programs/covpg.py runs/pg_33_G.jsonl runs/pg_33_H.jsonl          # coverage and bound, seconds
    python programs/brute.py runs/pg_33_G.jsonl runs/pg_33_H.jsonl          # second, simpler coverage check
    python programs/again.py 33 7995.45 .42,.459 38 29 1101001 777 300      # one group again: T=38, S=29, pattern, seed, seconds

The whole proof (4 = number of solves at a time; the state is written after every solve and the same command continues it), with a new tag instead of G and H:

    echo 4 > runs/k_pg_33_N.txt
    SEED=1 TL=400 FIRST=37,36,38,35,39,34,40,33,41 python -u programs/pgrid.py 33 N .42,.459 .42,.45,.456,.4595 7995.45 4,3,7,2,5,6 33 41 28 34

The second pass H used SEED=500000 TL=900 TG=300 HINT=runs/pg_33_G.jsonl: it lists all patterns afresh and takes from the first pass only the split into groups; every group is solved again. The largest group sizes were changed once during the first pass, so a repetition makes a slightly different split; the coverage check does not depend on it.

## Checks

- **Second computer** (Mac, ARM; `logs/second_computer/`): both coverage checks; 130 groups (the 12 with the most nodes and a random sample of the first pass) solved again with other seeds, all confirmed; eight true points contained; the control below refused.
- **True points are contained.** Varied true points, each checked with `violation()` on the original model and fixed up to period 13, are feasible in the relaxation with at least their value (tight solver gap, tolerance 1e-5): 14 points for the thresholds .42,.459 with `mc` (seed 21, values 1932.7 to 7994.7) and 14 for .42,.45,.456,.4595 with `mc` (seed 22, 4490.9 to 7994.7), model minus true value 0.000 to 0.001: `TOL=1e-5 MC=1 QMARGIN=0 SEC=70 python programs/check_ph.py 33 "lean:.42,.459,mc" 14 21 [plans]` (`logs/chk33_t21.log`, `logs/chk33_t22.log`). Earlier runs with a looser gap: 72 more points for these and other thresholds. None missing.
- **Every row family against many true plans** (28 December 2026, `programs/check_rows33.py`, with `rowfam.py` and `divplans.py`). For each plan, checked on the original model, all columns of the proof model are computed (both threshold sets, rows for T and S, pattern rows, escape term) and every row and bound is evaluated; then transfers and flows are fixed and the model must reach the true value. Run from this folder with `PYTHONPATH=programs`: `python programs/check_rows33.py 33 1200 11`; plans near the best ones with `GOOD=7000`.
  - 422 and 486 plans (`logs/check_rows33_s11.log`, `_s12.log`); on the second computer 479, 507 and 1092 plans (`logs/second_computer/rows_s811.log`, `_s812.log`, `_s814.log`), among them 203 worth 7000 or more. No row violated, no plan cut off. In one plan of the last run a quality limit of the original model itself is exceeded within the solver's tolerance (the two lines BOUND VIOLATED).
  - Single states (`programs/check_local.py 33 1500 3`): 204,904 and 205,083 states with contents and flows at their extremes and shares exactly at the thresholds, none violates a row (`logs/check_local_33_s3.log`, `logs/second_computer/local_s813.log`).
- **A target below the best plan is not proved** (`programs/ctrlpg.py`, two seeds each, `logs/ctrl_pg_7994.log`, `logs/ctrl_pg_7992.log`): with 7994.0 the pattern of the best plan stays open (relaxed plan 7995.02), with 7992.0 the pattern of an older plan is refuted (7992.92).
- **Filling and delivering exclude each other** in the original model file: `programs/excl.py`, 720 of 720 pairs forbidden by a row (`logs/excl_33.log`).
- **Relaxed plans above the target** (16 in the first pass, up to 8009.08): every one was given its best true flows (`programs/nlpph.py`, `logs/plans_pg_33_G.txt`). Six have true flows, the best is worth 7974.31; the others have none. All these groups are settled by the second set of thresholds.
- **An earlier series** (E, not included here, split by counts of transfers, seeds from 20000, 245 parts, 24 processor hours, stopped when the pattern split proved faster) settled many of the parts with T = 38 and 39 as well; nothing above the target there. It is not needed for the proof.
- One solve returned 0.9999995 for the extra variable, so its value reads 7995.45094; its proven bound is 7995.45116 (`programs/again.py` repeats it).

**Class.** The evidence rests on HiGHS in floating point (linear bounds and integer models), so the class is "solver", not "rigorous".

The earlier bound 8040 and its programs are in the history of this repository.
