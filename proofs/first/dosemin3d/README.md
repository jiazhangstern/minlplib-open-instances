# dosemin3d: lower bound 0.3 (numeric), not closed

Best known point 0.306255005 (centres and weights in `point.npz`, all variables in `dosemin3d.sol`; the library lists 1.324). Earlier lower bound: 0, trivial. Relative gap now 2.04e-2, so **not closed**. No earlier proof of a positive bound known to us. 

Evidence class F.

## Argument
Eight shots (two sizes) on six centres in a box; dose_i = sum of weight times a function of the centre, 0 <= weight <= 1.6, dose_i <= 2, one row on the weighted sum of doses; objective = sum of max(0, 1 - dose_i) over 491 points.
1. x493 <= 7.01 counts the shots, so at least one of the 8 is off. Shots 0/2, 1/3, 4/7, 5/6 are exchanged by renaming two centres: four classes, off = 0, 1, 4, 5. Lower limits on the number of shots are dropped (only weakens the bound).
2. Within a class, centres that carry the same shots are interchangeable and are numbered by their first coordinate.
3. Bound of a cell (a box for each centre): for any 0 <= lam <= 1, mu >= 0, nu >= 0 the penalty is at least sum lam - 2 sum mu - sum over centres of the largest value, over the box of the centre, of the sum over its shots of 1.6 max(0, sum_i (lam_i - mu_i + nu) D_i(p) - nu CW). The multipliers come from a linear program with column generation; they may be any numbers. The inner maxima (3 variables) are bounded by a branch and bound with second-order bounds.
4. Cells are cut until every bound is above the target.

## Result
Target 0.3: 657870 nodes, 329590 leaves, **0 open**, about 55 hours of processor time in several resumed runs. `tree_T0.3.json.xz` holds all leaves.

Evidence: **numeric**. The inner maxima and sums are in double precision with small allowances, not interval arithmetic. Smallest margin of a leaf above 0.3: 8e-8.

## Checks
- On a second computer (Mac, ARM): the cover again, 824 other last pieces confirmed (parts 101 and 500 of 797, `logs/second_computer.txt`), and `truth.py`, `model.py`, `solcheck.py` repeated without a failure.
- `model.py`: every coefficient of the dose rows and the other rows against the .gms file, difference 0 (`logs/model.txt`).
- `check.py`, own reader and own bound of the inner maxima (`chk.cpp`); only the multipliers come from `bb.py`. Leaves cover the whole box in all four classes, leaves removed by the numbering are valid (all of them checked); bounds confirmed for 1642 of 1642 sampled leaves (every 200th). **The other leaves were not checked a second time**: that would take about 5 days on 4 processors. First sample runs stopped with an error: the short search for multipliers gave up on some leaves; with the long search (now the fallback) those pass.
- `truth.py`: 400 sets of positions with best weights from a separate linear program; no true value below the bound of its leaf. Target 1e-3 above the best penalty refused in cells of half width 1 to 0 mm around the best point (`logs/truth.txt`).
- `solcheck.py`, `d3chk.py`: the point against every equation and bound of the raw .gms text, largest violation 1.1e-11. There is no .nl file of this model, so `violation()` cannot read it.

## Commands
Run `get_data.py` in the main folder first. Then, in this folder (C++17 compiler; Python with numpy, scipy, highspy; set OPENBLAS_NUM_THREADS=1):

```
xz -dk tree_T0.3.json.xz
python check.py tree_T0.3.json 0.3 200 1e9 0 4      # cover, and every 200th last piece, part 0 of 4: 33 minutes a part
python check.py tree_T0.3.json 0.3 1 1e9 101 797    # another sample
python truth.py tree_T0.3.json 0.3 400
python model.py
python solcheck.py dosemin3d.sol
python run.py 0.3 new.json 4 400000                 # the whole search (about 55 hours of processor time)
```

On processors other than x86 with Linux `gmax.cpp` is compiled without vector instructions; it is slower there and may differ in the last digits. `d3slp.py` found the point.
