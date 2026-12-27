# dosemin3d: lower bound 0.306225, closed (evidence class F)

Best known point 0.306255005 (centres and weights in `point.npz`, all variables in `dosemin3d.sol`; the library lists 1.324). Relative gap **9.80e-5**. Earlier lower bounds: 0 in the library, 0.3 in this project. No earlier proof known to us.

## Argument
Eight shots (two sizes) on six centres in a box; dose_i = sum of weight times a function of the centre, 0 <= weight <= 1.6, dose_i <= 2, one row on the weighted sum of doses; objective = sum of max(0, 1 - dose_i) over 491 points.
1. x493 <= 7.01 counts the shots, so at least one of the 8 is off. Shots 0/2, 1/3, 4/7, 5/6 are exchanged by renaming two centres: four classes, off = 0, 1, 4, 5. Lower limits on the number of shots are dropped (only weakens the bound).
2. Within a class, centres that carry the same shots are interchangeable and are numbered by their first coordinate.
3. Bound of a cell (a box for each centre): for any 0 <= lam <= 1, mu >= 0, nu >= 0 the penalty is at least sum lam - 2 sum mu - sum over centres of the largest value, over the box of the centre, of the sum over its shots of 1.6 max(0, sum_i (lam_i - mu_i + nu) D_i(p) - nu CW). The multipliers come from a linear program with column generation; they may be any numbers. The inner maxima (3 variables) are bounded by a branch and bound with second-order bounds.
4. Cells are cut until every bound is above the target.

## Result
**The tree was made for the target 0.306228; the recorded bound is 0.306225.** 983151 nodes, 432153 leaves, **0 open**, about 71 hours of processor time in several resumed runs with rising targets (0.3, 0.303, 0.305, 0.306, 0.306225, 0.306228; `logs/run_targets.txt`). `tree_T0.306228.json.xz` holds all leaves.
Reason for the difference: at the tree's own target the leaves with the smallest margins (below 1e-6) are too tight for the second program, which keeps a reserve of 1e-6. With the target 0.306225 for tree and check it refused 4 of the 315 leaves nearest the best point. So the tree was run on to 0.306228 and is checked against 0.306225, where every leaf has a stored margin of at least 3e-6. Closing needs 0.3062244.

Evidence: **numeric**. The inner maxima and sums are in double precision with small allowances, not interval arithmetic.

## Checks (all against 0.306225, on the final tree)
- On a second computer (Mac, ARM; `logs/second_computer/`): the cover again, all 698 leaves with a stored margin below 5e-6, all 346 leaves within 0.01 mm of the best point and 359 other leaves (part 333 of 1200) confirmed; the control 0.30626 refused; `truth.py` with 200 sets of positions passed. The random part ran with the checker before its last change.
- `check.py`, own reader and own bound of the inner maxima (`chk.cpp`); only the multipliers come from `bb.py`:
  - the leaves cover the whole box in all four classes; leaves removed by the numbering are valid (all of them checked);
  - all 346 leaves within 0.01 mm of the best point confirmed (`NEAR=0.01`);
  - all 698 leaves with a stored margin below 5e-6 confirmed (`MARGIN=5e-6`);
  - 2166 of 2166 sampled leaves (every 199th of the whole tree) confirmed.
  - **The other leaves were not checked a second time.**
- Two faults of the checker, both in the search for multipliers, both fixed: it gave up after a short search; and in one of the 698 leaves neither search left enough room for the reserve (`logs/check_margin_part2_first_try.txt`). It now tries up to five searches; a leaf counts only if one set of multipliers passes the whole check. The parts `near`, `every199` and `margin` 0, 1, 3 ran with the version before the last change, `margin` 2 with the present one.
- Control: the present checker refuses the targets 0.30626 and 0.3065 (above the best point) in the leaves at the best point (`logs/check_control.txt`).
- `truth.py`: 2000 sets of positions with best weights from a separate linear program; no true value below the bound of its leaf. Target 1e-3 above the best penalty refused by `bb.py` in cells of half width 1 to 0 mm around the best point (`logs/truth.txt`).
- `model.py`: every coefficient of the dose rows and the other rows against the .gms file, difference 0 (`logs/model.txt`).
- `solcheck.py`, `d3chk.py`: the point against every equation and bound of the raw .gms text, largest violation 1.1e-11. There is no .nl file of this model, so `violation()` cannot read it.

## Commands
Run `get_data.py` in the main folder first. Then, in this folder (C++17 compiler; Python with numpy, scipy, highspy; set OPENBLAS_NUM_THREADS=1):

```
xz -dk tree_T0.306228.json.xz
NEAR=0.01 python check.py tree_T0.306228.json 0.306225 1 1e9 0 1       # leaves next to the best point, about an hour
MARGIN=5e-6 python check.py tree_T0.306228.json 0.306225 1 1e9 0 1     # smallest margins, about half an hour
python check.py tree_T0.306228.json 0.306225 199 1e9 0 4               # every 199th leaf, part 0 of 4
NEAR=0.001 python check.py tree_T0.306228.json 0.30626 1 1e9 0 1       # control above the best point, must fail
python truth.py tree_T0.306228.json 0.306225 2000
python model.py
python solcheck.py dosemin3d.sol
python run.py 0.306228 new.json 4 400000                               # the whole search (about 71 hours of processor time)
```

On processors other than x86 with Linux `gmax.cpp` is compiled without vector instructions; it is slower there and may differ in the last digits. `d3slp.py` found the point.
