# mpbp_21: upper bound 12524.181 (class: solver), point 12522.939962

**Closed** within 1e-4: relative gap 9.91e-05. Maximisation. The largest bound of the solver is 12524.1800; 12524.181 is that number rounded up. Earlier bound of this project: 12571. The best published values known to us are 12692.4159 (bound) and 12396.4476 (point), from Ovalle, Bhatia, Laird and Grossmann, Ind. Eng. Chem. Res. 65(7), 2026. No earlier proof known to us.

The point (`solutions/points/mpbp_21.sol`, 62 transfers, violation 5.7e-14 on the original model) has the value 12522.939962303, so a bound up to 12524.1923 closes the case. It was found by the search itself: a relaxed plan of the tree, with its best true flows.

The proof uses the target 12524.17: a part is closed if the solver's proven bound is at most the target + 0.02. Better points were found while the proof was running, so the target was raised several times (12500, 12502.60, 12515.42, 12520.84 or 12520.85, 12524.17). Parts closed at a lower target are valid for the higher one.

The method is the one of `../mpbp_30/`. `mpbp_21` needs less of it: only one quality has limits that matter, and the trees use two kinds of questions and no McCormick rows.

## Relaxation (`programs/cls.py`, function `buildc`; `programs/esc30.py`)

The instance: 4 supplies (periods 0 to 4), 14 tanks in three layers (4 to 8, 9 to 13, 14 to 17), 4 customers (18 to 21), 10 periods (0 to 9). The supplies have the qualities 4.61, 3.47, 2.18 and 4.98; customer 18 accepts at most 4.21, customer 20 at most 4.35, customer 21 at most 4.06; customer 19 accepts everything. The limits of the other qualities cannot be violated.

The model has the amounts, one on/off variable per transfer, balances of amount and of "amount times quality" (exact), and the rows below. Proportional mixing is the only thing relaxed: what leaves a tank may have another quality than what stays. Rows with a quality limit are widened by 1e-5.
- **Thresholds.** For every tank of the first layer one on/off variable each for "quality above 4.06" and "above 4.35". In single parts further thresholds for single tanks (field `vv` of a record, key 0.tank): a relaxed plan above the target gets thresholds at the content qualities where its outflow differs most from its content (`programs/adapt.py`). A threshold is only a further on/off variable; it removes no true plan.
- **At most T transfers at the fixed cost of T** in place of exactly T (field `slk`): a plan with T transfers keeps its value.
- **60 valid inequalities** for single first-layer tanks in the periods up to the last supply (`programs/fen_21.jsonl`, made by `programs/fenchel.py` and selected by `programs/fensel.py`). The right-hand side of each is the proved maximum over everything one tank can do, plus 1e-6.
- **Escape variable** (`programs/escape.py`): value 1 allows the empty plan and is worth exactly the target. "Cutoff" means: the solver's proven bound is at most target + 0.02.
- **Earliest schedule**: a transfer that could take place one period earlier at equal cost and with the same amounts does so.
- Plans with a filling so late that the content cannot reach a customer any more are left out. Such a filling only costs money, so nothing better is lost.

## Why no better plan is lost: one argument per rule

Claim to be shown: if a plan worth more than 12524.19 existed, some closed part would have a relaxed plan of at least that value, against its proven bound. The argument picks one suitable plan (steps 1 to 3) and then follows it through the tree (steps 4 to 10). There is **no symmetry rule** in any of the programs.

1. **Impossible transfers** (`cls.py`, `keep`). Left out are transfers whose largest amount is below the smallest amount 1, supplies in periods without supply (the supplied amount is an equation), and transfers out of a tank before anything can have reached it (all tanks start empty). No plan uses them, except a supply transfer with amount 0, which the smallest amount 1 forbids.
2. **Fillings that come too late** (`latest`, `Lt`). Let a tank be filled after the last period from which its content can still reach a customer (6, 7 and 8 for the three layers). All transfers out of it afterwards are again too late or impossible. Take all these late transfers out at once. The upstream tanks then keep more, never above what they held before the late transfer, because they get nothing afterwards: their own last useful filling is one period earlier, and the last supply arrives in period 4. Their quality does not change and no delivery is touched. Every transfer between tanks costs the fixed 30.15 and a positive amount per unit, so the value rises and the number of transfers falls. The new plan lies in the tree of its own number of transfers; every number has a tree.
3. **Earliest schedule** (`cls.py`, rows under `sh`). Let b send f to d in period t, let b not be filled in t-1, let there be no transfer from b to d in t-1, and, for a tank d, let d send nothing in t-1; for a customer d, let d get nothing in t-1, let no smallest delivery be asked for in t and let the largest delivery in t-1 not be below the one in t. Then the transfer can take place in t-1: b already holds the same mixture with at least f in it (nothing entered in t-1); a tank d is not sending in t-1, it is being filled in t anyway, so it holds at most its content of the end of t (the capacity is the same in all periods), and its mixture at the end of t is the same because mixing does not depend on the order. Cost, price and amount limits of the link are the same in t and t-1: true for all 306 pairs of neighbouring periods that the rule uses, and checked by an assertion whenever the model is built. Number of transfers and value stay the same and the sum of the periods falls by one, so after finitely many moves no move is left. A plan without a possible move satisfies all rows of the rule: each row says "if the transfer is used, one of the obstacles is present". Step 2 stays valid, because moves only go to earlier periods.
4. **"Filled" means filled** (`YIN`). y(b,t) is not a decision of its own. In the relaxation it is set to 1 exactly if there is a transfer into b in t. With this choice all rows with y hold: receiving and sending exclude each other in the original model, and without a transfer into b nothing about the content changes. So the row "y at most the sum of the transfers into b" removes no plan. Without it the rule of step 3 could be avoided by y = 1 without a filling.
5. **Thresholds** (rows `thr`, field `vv`). For a tank content of quality c and a threshold v the on/off variable is set to 1 exactly if c > v; while a tank is empty it keeps its last value, before the first filling it is 0. Then all rows hold: amount times quality lies on the right side of v times the amount, for the content and for everything sent out of it (same quality); a higher threshold is passed only if the lower one is; the variable changes only in a period with a filling; a delivery to a customer with limit v needs quality at most v, so the variable is 0. Any set of thresholds is therefore allowed, also a different one in every part; how they were found plays no role. (The setting `LEVELS` also gives the second layer a quality cell from 0 to 2.18, the lowest quality of a supply. No mixture needs it: a true plan always uses the other cell, 2.18 to 4.98.)
6. **Inequalities of a single tank** (`fenchel.py`). Each is a linear inequality over the variables of one first-layer tank up to the last supply. Its right-hand side is the proven maximum (integer model, solver) over everything the rows of this one tank allow, plus 1e-6. These rows are part of the model and hold for the plan chosen above, so the inequality holds as well.
7. **Number of transfers** (field `slk`). In the tree of T transfers, "exactly T" is replaced by "transfers + s = T, 0 <= s <= T, and s costs the fixed cost of a transfer per unit". The plan with T transfers has s = 0 and its true value.
8. **Questions.** Y b t: is tank b filled in period t? Z s t b: is there a transfer from s to b in period t? Each answer fixes one on/off variable. The part with the true answers contains the plan.
9. **Exclusions** (`probe.py`, `probe` and `askq`; field `fx`). In a part, one filling or transfer is set to c in a linear relaxation of that part. If the maximum is at most the target + 1e-6 or there is no solution, every plan in this part with value c is worth at most that, so a better plan has the value 1 - c, which is then fixed. With reduced costs the same follows from the dual solution (margin 1e-3). Exclusions are found one after the other, each with the earlier ones in place, and handed down to the parts below, which contain fewer plans. The plan chosen above is worth more than 12524.19, so it is never excluded. `probe` uses the linear relaxation without quality, `askq` the one with quality; **the second pass uses no exclusion of `askq`** (see Result). The option `objective_bound` stops a linear program as soon as its dual value is below the target; it saves time and is not needed for the argument.
10. **Escape variable** (`escape.py`). With e = 0 the model is unchanged. With e = 1 the empty plan is allowed and worth exactly the target. So the maximum of the model is at least the value of every plan of the part, and a proven bound of at most the target + 0.02 closes it. e only serves to give the solver a start.

Together: the plan chosen in steps 1 to 3 has some number T of transfers; in the tree of T its true answers lead to a closed part (`covct.py`: every question has both answers closed); its variables satisfy all rows there by steps 4 to 10; so the bound of that part is at least its value. All bounds are at most 12524.181.

What this rests on besides the argument: that the programs say what is written here (checked with true plans, below) and that HiGHS gives correct bounds in floating point.

## Split (`programs/ctree.py`)

One tree for every number T of transfers (0 to 53, 54, ..., 72, 73 and more). Every inner node asks one yes/no question; both answers must be closed. Before every solve, a small linear program (no quality, with the inequalities) is solved once with every filling and transfer switched on and once switched off; sides with a bound of at most the target are excluded. After a solve without an end, the next question comes from the linear program with quality of the part itself: every undecided filling and transfer is switched off and on, and the one that lowers the bound most on both sides is asked. "Skip" in a state file: the part was split further without a solve of its own.

## Result

One tree for every number of transfers, and every tree was computed twice with different random seeds, on three computers with the same programs and solver version (HiGHS 1.16.1). No number has a seed in common between its two passes. No part is closed as "infeasible".

| | first pass | second pass |
|---|---|---|
| solver restarts | off | allowed |
| exclusions from the linear program with quality | used | not used |
| closed parts | 1,396 | 1,579 |
| solver hours of all recorded solves (one thread each) | 56 | 16 |
| bound | 12524.1800 | 12524.1799 |

| transfers | first pass: parts, largest bound, seeds | second pass: parts, largest bound, seeds |
|---|---|---|
| up to 53 | 2, 12502.6000, 3400003 to 3400004 | 4, 12524.1700, 3860091 to 3860094 |
| 54 | 15, 12502.6000, 3400008 to 3400033 | 22, 12524.1700, 2210008 to 3860090 |
| 55 | 56, 12520.8400, 3450038 to 3470144 | 67, 12524.1700, 2230001 to 3860089 |
| 56 | 90, 12520.8426, 3470150 to 3470323 | 135, 12524.1782, 4200001 to 4250339 |
| 57 | 136, 12524.1776, 3470329 to 3480594 | 205, 12524.1797, 4400001 to 4400774 |
| 58 | 200, 12520.8488, 3500007 to 3530400 | 231, 12524.1797, 4100001 to 4160231 |
| 59 | 177, 12524.1799, 3530409 to 3540753 | 189, 12524.1791, 3910002 to 3910202 |
| 60 | 192, 12524.1796, 2320008 to 2320384 | 187, 12524.1798, 3900002 to 3900218 |
| 61 | 150, 12524.1800, 2310007 to 2310610 | 153, 12524.1798, 3800002 to 3880154 |
| 62 | 140, 12524.1757, 2300006 to 2300798 | 141, 12524.1799, 3700002 to 3850295 |
| 63 | 150, 12520.8588, 2100025 to 2100953 | 153, 12524.1783, 3600002 to 3850293 |
| 64 | 46, 12520.8499, 3050070 to 3150196 | 48, 12524.1799, 4000001 to 4050048 |
| 65 | 27, 12515.4299, 3000006 to 3050080 | 27, 12520.8579, 2220001 to 2220027 |
| 66 | 4, 12520.8495, 3150160 to 3150166 | 4, 12520.8589, 2240001 to 2240004 |
| 67 | 3, 12502.6081, 3200003 to 3200006 | 4, 12524.1700, 2200001 to 3870008 |
| 68 | 3, 12502.6000, 3200008 to 3200011 | 3, 12502.6000, 2200003 to 2200008 |
| 69 | 1, 12502.6000, 3200012 | 2, 12524.1700, 3870009 to 3870010 |
| 70 | 1, 12502.6000, 3200013 | 1, 12515.4200, 2200112 |
| 71 | 1, 12502.6000, 3200014 | 1, 12515.4200, 2200113 |
| 72 | 1, 12502.6000, 3200015 | 1, 12515.4200, 2200114 |
| 73 and more | 1, 12502.6000, 3200016 | 1, 12515.4200, 2200115 |

The second pass takes the questions and thresholds from the first one. Every exclusion and every closed part is computed again. So the two passes share the relaxation, the thresholds and most of the split, but no solver result.

Why the second pass leaves out the exclusions with quality: they occur so rarely that the tests with true plans hardly met them. Most of the second pass was run with this rule switched off (`NOQX=1`). In the trees that had been started before the switch existed, the parts that could contain such an exclusion were computed again without it. No part listed in the second pass depends on the rule.

## How to repeat

Run `get_data.py` in the main folder first. In this folder (Python with numpy, scipy, casadi, highspy 1.16.1, pyscipopt, pandas):

    cp -R programs work; mkdir -p runs work/sol; cp ../../../solutions/points/mpbp_21.sol work/sol/
    python work/covct.py 54 72 state/first_*.xz          # coverage and bound of the first pass, seconds
    python work/covct.py 54 72 state/second_*.xz         # the same for the second pass
    python work/count_parts.py 62 state/second_62.jsonl.xz state/first_62.jsonl.xz      # second, independent coverage check of one tree
    bash run_tree.sh 69 1 N69                            # one tree solved again with a new seed (68 to 72, low, high: a few minutes or less)

`covct.py` and `count_parts.py` read only the state files and share no code with the search or with each other. A whole pass needs the hours given above; `run_tree.sh` explains its arguments. The order of the solves depends on the running times, so a repetition makes a slightly different split; the coverage checks do not depend on it.

## Checks

- **Coverage, twice** (`logs/coverage.txt`, `logs/count_parts.txt`). `covct.py` follows the questions; `count_parts.py` tests for each number of transfers from 54 to 67 whether every combination of answers lies in a closed part. Both find both passes complete. With one randomly chosen needed part taken out, `count_parts.py` refused the proof every time (40 parts per tree, or all where there are fewer).
- **The model against the original file** (`programs/own_rows.py`, own reader `own_nl.py`, `logs/rows.txt`). Each of the 5,181 rows, bounds and objective terms of the basic model (without quality, without the earliest-schedule rule) is implied by the linear rows of `mpbp_21.nl`, once fillings that come too late are left out (step 2): shown by maximising every row over the original rows. The same holds for the 60 inequalities of `fen_21.jsonl`.
- **True plans are contained** (`programs/own_plans.py`, `logs/plans.txt`). Random plans, made with own moves and flows and checked on the original file, are followed through the tree by their true answers. The relaxation of the closed part they reach, with its thresholds, exclusions and answers, must allow them with at least their value. First pass: 3,035 plans with 52 to 72 transfers; second pass: 3,151 plans with 53 to 70. Every plan reached a closed part and was allowed there, and none is worth more than the bound of its part.
- **Exclusions** (`logs/exclusions.txt`). With a target just below the value of a true plan, no exclusion may contradict the plan. `programs/own_excl.py`: 187 plans and 6,810 exclusions of the first pass, none wrong, but no exclusion with quality among them. `programs/check_askq2.py`, made to provoke that kind: 3,196 parts around 478 true plans with values up to 12522.9, 1,917 exclusions with quality and 235,757 without, none wrong; with the target put 20 above the value the same test reports 9 contradictions, as it must. `programs/check_excl.py` computed a sample of 5,123 recorded exclusions of the second pass again with another algorithm: all confirmed, all in the linear program without quality.
- **A target that is too low is not proved** (`programs/low_target.py`, `logs/low_target.txt`). The closed part that holds the best plan (12522.94), solved with the target 12522.89: not closed, a plan worth 12523.3781 is found in the relaxation. With the target 12520.94: not closed, 12521.0039.

**What these checks do not cover.** Both passes use the same relaxation and the same argument for it; the checks above test it with plans and rows, they do not replace the argument. The best plans with few transfers in our test runs are far below the target (54: 8,276, 55: 8,803, 56: 10,403, 57: 10,866, 58: 10,954, 59: 11,762, 60: 12,295), so for these numbers the tests say little about the region near the target.


**Class.** The evidence rests on HiGHS in floating point (linear bounds and integer models), so the class is "solver", not "rigorous".

The earlier bound 12571 and its programs are in the history of this repository.
