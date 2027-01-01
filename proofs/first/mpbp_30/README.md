# mpbp_30: upper bound 8230.711 (class: solver), point 8229.903663

**Closed** within 1e-4: relative gap 9.81e-05. Maximisation. The largest bound of the solver is 8230.7100; 8230.711 is that number rounded up. Earlier bound of this project: 8290. The best published values known to us are 8331.8982 (bound) and 8162.3218 (point), from Ovalle, Bhatia, Laird and Grossmann, Ind. Eng. Chem. Res. 65(7), 2026. No earlier proof known to us.

The point (`solutions/points/mpbp_30.sol`, 48 transfers, violation 1.3e-13 on the original model) has the value 8229.903663129, so a bound up to 8230.7267 closes the case. It was found by the search itself: a relaxed plan in the tree for 48 transfers, with its true flows.

The proof uses the target 8230.70: a part is closed if the solver's proven bound is at most the target + 0.02. Better points were found while the proof was running, so the target was raised three times (8217.40, 8222.77, 8224.30, 8230.70). Parts closed at a lower target are valid for the higher one. The last two better points (8223.508410 and 8229.903663) lay in parts that were still open when they were found.

## Relaxation (`programs/cls.py`, function `buildc`; `programs/esc30.py`)

Amounts, one on/off variable per transfer, balances of amount and of "amount times quality" (exact), on/off thresholds for the quality of every tank content, rows with quality widened by 1e-3, earliest-schedule rule. In addition:
- **Thresholds of single tanks** (field `vv` of every record). A relaxed plan above the target gets thresholds at the content qualities where its outflow differs most from its content (`programs/adapt.py`). A threshold is only a further on/off variable; it removes no true plan. If thresholds alone do not exclude the plan, the amounts of the three sources (recovered from amount and the two qualities) must not be negative in single tanks (`programs/tri.py`, key 9.tank of the field).
- **McCormick rows** for the proportional outflow between neighbouring thresholds: field `mc` of a record. 1: for all tanks; 0 (later parts, about twice as fast): only for the tanks with key 8.tank in the field `vv` (8, 10, 12, 13). Leaving rows out only weakens the relaxation.
- **At most T transfers at the fixed cost of T** in place of exactly T (field `slk`): a plan with T transfers keeps its value.
- **60 valid inequalities** for one first-layer tank in the periods up to the last supply (`programs/fen_30.jsonl`, made by `programs/fenchel.py`). The right-hand side of each is the proved maximum over everything one tank can do, plus 1e-6.
- **Escape variable** (`programs/escape.py`): value 1 allows the empty plan and is worth exactly the target. "Cutoff" means: the solver's proven bound is at most target + 0.02.
- **Earliest schedule** (rows in `cls.py`): a transfer that could take place one period earlier at equal cost and with the same amounts does so. From 28 December, 23:14 UTC, also "a tank counts as being filled only if there is a transfer into it" (`YIN`); without that row the solver could avoid the rule and had to exclude many copies of one plan. Parts closed before were closed without the row, so with a weaker model.
- Plans with a filling so late that the content cannot reach a customer any more are left out. Such a filling only costs money, so nothing better is lost.

## Why no better plan is lost: one argument per rule

Claim to be shown: if a plan worth more than 8230.72 existed, some closed part would have a relaxed plan of at least that value, against its proven bound. The argument picks one suitable plan (steps 1 to 3) and then follows it through the tree (steps 4 to 11). There is **no symmetry rule** in any of the programs, and no tank is exchangeable with another (capacities or costs differ).

1. **Impossible transfers** (`cls.py`, `keep`). Left out are transfers whose largest amount is below the smallest amount 1, supplies in periods without supply (the supplied amount is an equation), and transfers out of a tank before anything can have reached it (all tanks start empty). No plan uses them, except a supply transfer with amount 0, which the smallest amount 1 forbids.
2. **Fillings that come too late** (`latest`, `Lt`). Let a tank of layer 1 or 2 be filled after the last period from which its content can still reach a customer (layer 1: 11, layer 2: 12; for layer 0 it is 10). All transfers out of it afterwards are again too late or impossible. Take all these late transfers out at once. The upstream tanks then keep more, never above what they held before the late transfer, because they get nothing afterwards: their own last useful filling is one period earlier, and the last supply arrives in period 5. Their quality does not change and no delivery is touched. Every transfer between tanks costs the fixed 26.46 and a positive amount per unit, so the value rises and the number of transfers falls. The new plan lies in the tree of its own number of transfers; every number has a tree.
3. **Earliest schedule** (`cls.py`, rows under `sh`). Let b send f to d in period t, let b not be filled in t-1, let there be no transfer from b to d in t-1, and, for a tank d, let d send nothing in t-1; for a customer d, let d get nothing in t-1, let no smallest delivery be asked for in t and let the largest delivery in t-1 not be below the one in t. Then the transfer can take place in t-1: b already holds the same mixture with at least f in it (nothing entered in t-1); a tank d is not sending in t-1, it is being filled in t anyway, so it holds at most its content of the end of t (the capacity is the same in all periods), and its mixture at the end of t is the same because mixing does not depend on the order. Cost, price and amount limits of the link are the same in t and t-1: true for all 400 pairs of neighbouring periods that the rule uses, and checked by an assertion whenever the model is built. (Links out of tanks have another largest amount only in period 0, when no tank can send yet; the limits of supply links do change, but supplies are never moved.) Number of transfers and value stay the same and the sum of the periods falls by one, so after finitely many moves no move is left. A plan without a possible move satisfies all rows of the rule: each row says "if the transfer is used, one of the obstacles is present". Step 2 stays valid, because moves only go to earlier periods.
4. **"Filled" means filled** (`YIN`). y(b,t) is not a decision of its own. In the relaxation it is set to 1 exactly if there is a transfer into b in t. With this choice all rows with y hold: receiving and sending exclude each other in the original model, and without a transfer into b nothing about the content changes. So the row "y at most the sum of the transfers into b" removes no plan. Without it the rule of step 3 could be avoided by y = 1 without a filling.
5. **Thresholds** (rows `thr`, field `vv`). For a tank content of quality c and a threshold v the on/off variable is set to 1 exactly if c > v; while a tank is empty it keeps its last value, before the first filling it is 0. Then all rows hold: amount times quality lies on the right side of v times the amount, for the content and for everything sent out of it (same quality); a higher threshold is passed only if the lower one is; the variable changes only in a period with a filling; a delivery to a customer with limit v needs quality at most v, so the variable is 0. Any set of thresholds is therefore allowed, also a different one in every part; how they were found plays no role.
6. **McCormick rows** (field `mc`, key 8.tank). Let the content I (at most the capacity C) have quality c between two neighbouring thresholds a and e, and let f of it be sent on one link, F = min(largest amount of the link, C), R = F/C. Then R(c-a)I <= (c-a)F = (c-a)f + (c-a)(F-f) <= (c-a)f + (e-a)(F-f), which is the first row; the second is the same with e-c. If the content lies in another interval, the row is switched off by the threshold variables with the constant F times (largest - smallest quality), which is enough because each side is at most that large.
7. **Amounts of the three sources** (`tri.py`, key 9.tank). Amount and the two "amount times quality" are three linear functions of the amounts of the three sources, and the 3 by 3 matrix is invertible. For a true plan the recovered amounts are the true ones, so they are not negative. The further rows are those of step 6 for the share of one source (between 0 and 1).
8. **Inequalities of a single tank** (`fenchel.py`). Each is a linear inequality over the variables of one first-layer tank up to the last supply. Its right-hand side is the proven maximum (integer model, solver) over everything the rows of this one tank allow, plus 1e-6. These rows are part of the model and hold for the plan chosen above, so the inequality holds as well.
9. **Number of transfers** (field `slk`). In the tree of T transfers, "exactly T" is replaced by "transfers + s = T, 0 <= s <= T, and s costs the fixed cost of a transfer per unit". The plan with T transfers has s = 0 and its true value.
10. **Questions** (`case30.py`, `fixer`). Every question is a statement about the plan, true or false; the part with the true answer contains the plan. E q b: some transfer leaves tank b with quality q above the limit, that is, with the threshold variable at the limit equal to 1. Answer no: "transfer and variable are not both 1" for every transfer out of b; answer yes: at least one transfer with both 1. R q b t: the same for period t. After the last supply a first-layer tank is never filled again and its quality stays the same, so one question covers all later periods. Y, Z and D are one variable or one linear row. If no tank of a layer sends out anything above limit q, all contents further down are mixtures of good contents and respect q by themselves; the rows for q are then left out there (`drop`), which only weakens the relaxation. At the root and in the exclusions of step 11 without quality, all quality rows are left out.
11. **Exclusions** (`probe.py`, `probe` and `askq`; field `fx`). In a part, one filling or transfer is set to c in a linear relaxation of that part (rows of steps 1 to 10, with or without quality). If the maximum is at most the target + 1e-6 or there is no solution, every plan in this part with value c is worth at most that, so a better plan has the value 1 - c, which is then fixed. With reduced costs the same follows from the dual solution (margin 1e-3). Exclusions are found one after the other, each with the earlier ones in place, and handed down to the parts below, which contain fewer plans. The plan chosen above is worth more than 8230.72, so it is never excluded. The option `objective_bound` stops a linear program as soon as its dual value is below the target; it saves time and is not needed for the argument.
12. **Escape variable** (`escape.py`). With e = 0 the model is unchanged. With e = 1 the empty plan is allowed and worth exactly the target. So the maximum of the model is at least the value of every plan of the part, and a proven bound of at most the target + 0.02 closes it. e only serves to give the solver a start.

Together: the plan chosen in steps 1 to 3 has some number T of transfers; in the tree of T its true answers lead to a closed part (`covct.py`: every question has both answers closed); its variables satisfy all rows there by steps 4 to 11; so the bound of that part is at least its value. All bounds are at most 8230.72.

What this rests on besides the argument: that the programs say what is written here (checked with true plans, below) and that HiGHS gives correct bounds in floating point.

## Split (`programs/ctree.py`)

One tree for every number T of transfers (0 to 40, 41, ..., 52, 53 and more). Every inner node asks one yes/no question; both answers must be closed. Questions: E q b (tank b ever sends out a mixture above the customer's limit of quality q), R q b t (it does so in period t), Y b t (tank b is filled in period t), Z s t b (transfer from s to b in period t).

A further question, put by hand in the first pass: **D j k**, does the plan use at least k of the transfers of reference plan j (`programs/refs_30.json`; plan 0 is the best plan known until 29 December, 46 transfers; plan 1 its 18 supply transfers; plan 2 the best plan until 31 December, 47 transfers; plan 3 its 19 supply transfers)? It is one linear row, and every plan answers it with yes or no. The part around the best plan needs thresholds .001 apart but is small; the other part does not contain the best plan and needs few thresholds. The supply transfers are the better choice (plans 1 and 3): the equally good schedules of a plan differ only in the times of the transfers between tanks, so the answer yes holds all of them.

**Exclusions** (`programs/probe.py`). Before every solve below the E and R questions, the small linear program (no quality, with the inequalities) is solved once with every filling and transfer switched on and once switched off. If one side has a bound of at most the target, nothing better lies there and the other side is fixed.

**Questions from the linear program with quality** (`probe.askq`, from 29 December, about 05:00 UTC). After a solve without an end the next question comes from the linear program of the part itself: every undecided filling and transfer is switched off and on, and the one that lowers the bound most on both sides is asked. A side with a bound of at most the target is excluded as above. "Skip" in the state file: the part was split further without a solve of its own.

## Result

One tree for every number of transfers, and every tree was computed twice with different random seeds, on three computers with the same programs and solver version (HiGHS 1.16.1). No seed occurs in two state files. No part is closed as "infeasible".

| | first pass | second pass |
|---|---|---|
| solver restarts | off | allowed |
| closed parts | 10,126 | 10,650 |
| solver hours of all recorded solves (one thread each) | 297 | 84 |
| bound | 8230.7097 | 8230.7100 |

| transfers | first pass: parts, largest bound, seeds | second pass: parts, largest bound, seeds |
|---|---|---|
| up to 40 | 1, 8217.4000, 3 | 1, 8222.7700, 905001 |
| 41 | 1057, 8224.3001, 800005 to 802113 | 1244, 8224.3045, 1800001 to 1801431 |
| 42 | 1725, 8224.3083, 700005 to 703449 | 1798, 8224.3096, 1700001 to 1701871 |
| 43 | 1774, 8224.3099, 500009 to 503547 | 1928, 8224.3087, 1600001 to 1602082 |
| 44 | 1646, 8222.7794, 300009 to 303292 | 1687, 8222.7799, 1300001 to 1301728 |
| 45 | 1324, 8217.4099, 100005 to 162657 | 1338, 8222.7799, 1100001 to 1101352 |
| 46 | 1311, 8222.7797, 1 to 32906 | 1326, 8222.7800, 1000001 to 1001341 |
| 47 | 775, 8222.7800, 200002 to 201627 | 795, 8224.3100, 1200001 to 1200815 |
| 48 | 378, 8230.7097, 400002 to 400809 | 394, 8230.7100, 1400001 to 1450098 |
| 49 | 103, 8224.3091, 600002 to 600230 | 107, 8224.3099, 1500001 to 1500111 |
| 50 | 28, 8217.4000, 10 to 191 | 28, 8222.7700, 902001 to 902028 |
| 51 | 2, 8217.4000, 11 to 12 | 2, 8222.7700, 903001 to 903002 |
| 52 | 1, 8217.4000, 4 | 1, 8222.7700, 904001 |
| 53 and more | 1, 8217.4000, 2 | 1, 8222.7700, 901001 |

The second pass takes the questions and thresholds from the first one. Every exclusion and every closed part is computed again. So the two passes share the relaxation, the thresholds and most of the split, but no solver result.

## How to repeat

Run `get_data.py` in the main folder first. In this folder (Python with numpy, scipy, casadi, highspy 1.16.1, pyscipopt, pandas):

    cp -R programs work; mkdir -p runs work/sol; cp ../../../solutions/points/mpbp_30.sol work/sol/
    python work/covct.py 41 52 state/first_*.xz          # coverage and bound of the first pass, seconds
    python work/covct.py 41 52 state/second_*.xz         # the same for the second pass
    python work/count_parts.py 48 state/second_48.jsonl.xz state/first_48.jsonl.xz      # second, independent coverage check of one tree
    bash run_tree.sh 50 1 N50                            # one tree solved again with a new seed (50, 51, 52, low, high: about a minute or less)

`covct.py` and `count_parts.py` read only the state files and share no code with the search or with each other. A whole pass needs the hours given above; `run_tree.sh` explains its arguments. The order of the solves depends on the running times, so a repetition makes a slightly different split; the coverage checks do not depend on it.

## Checks

- **Coverage, twice** (`logs/coverage.txt`, `logs/count_parts.txt`). `covct.py` follows the questions; `count_parts.py` tests for each number of transfers from 41 to 50 whether every combination of answers lies in a closed part. Both find both passes complete. With one randomly chosen needed part taken out, `count_parts.py` refused the proof every time (40 parts per tree, all 28 for 50 transfers).
- **The model against the original file** (`programs/own_rows.py`, own reader `own_nl.py`, `logs/rows.txt`). Each of the 5,422 rows, bounds and objective terms of the basic model (without quality, without the earliest-schedule rule) is implied by the linear rows of `mpbp_30.nl`, once fillings that come too late are left out (step 2): shown by maximising every row over the original rows. The same holds for the 60 inequalities of `fen_30.jsonl`.
- **True plans are contained** (`programs/own_plans.py`, `logs/plans.txt`). Random plans, made with own moves and flows and checked on the original file, are followed through the tree by their true answers. The relaxation of the closed part they reach, with its thresholds, exclusions and answers, must allow them with at least their value. First pass: 2,263 plans with 39 to 52 transfers; second pass: 4,641 plans with 38 to 52. Every plan reached a closed part and was allowed there, and none is worth more than the bound of its part.
- **Exclusions** (`programs/own_excl.py`, `logs/exclusions.txt`). With a target just below the value of a true plan, no exclusion may contradict the plan: 450 plans, 3,164 exclusions and 143 with quality, none wrong.
- **A target that is too low is not proved** (`programs/low_target.py`, `logs/low_target.txt`). The closed part that holds the best plan (8229.9037), solved with the target 8229.8037: not closed, a plan worth 8229.9375 is found in the relaxation. The same for the plan worth 8223.5084 with the target 8223.4084: not closed, 8223.6008.

**What these checks do not cover.** Both passes use the same relaxation and the same argument for it; the checks above test it with plans and rows, they do not replace the argument. The best plans with 41, 42 and 43 transfers in our test runs are worth 5,642, 6,589 and 6,864, far below the target, so for these numbers the tests say little about the region near the target.


**Class.** The evidence rests on HiGHS in floating point (linear bounds and integer models), so the class is "solver", not "rigorous".

The earlier bound 8290 and its programs are in the history of this repository.
