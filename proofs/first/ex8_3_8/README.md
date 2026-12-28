# ex8_3_8: at most five stirred tanks, largest c in a product with a = 0.3

**Result: every network has objective >= -3.4000012 (before: -3.750383); best point -3.2561190923; gap 4.4e-2, not closed.**

Cover: 1287 start boxes, 21355 closed boxes; 17797 have a certificate, the others hold no sorted tuple. All 17797 were solved again and judged by `cert5.py`: largest bound 3.40000085, limit 3.40000113, no fault in the coverage, none failed. In the first run parts 0 and 2 stopped on an assertion (an LP answer that was not convex in b, `logs/cert8_*_first.log`); the program now rejects such an answer and tries the next grid, with the same condition, and both parts were continued.

Second computer (Mac, ARM; `logs/second_computer/`): coverage without fault and all 17,797 certificates judged again, in eight parts. 32 boxes of parts 0 and 1 first ran into the time limit of 60 s on a busy machine (listed as failed in `cert_0.log`, `cert_1.log`); solved again alone, all are below the limit (`fails01.log`). Controls there: none of 89 boxes closes with a target below the best value; 250 other random networks, none above its bound.

Controls: `logs/ctl8.log`: 51 boxes around the levels of the best point, smallest bound 2.4e-4 above its value; none closes with a target below that value; 48 of 49 damaged certificates got a worse bound (the damage of the other one had no effect on it). `logs/snd8_*.log`: 216 random networks with product a = 0.3 and values up to 3.08, none above the bound of its box, smallest distance 3.6e-3.

An earlier proof of the optimum exists: A. Alviz-Meza, preprint, version 1.3, https://doi.org/10.5281/zenodo.25639089 (no network exceeds 3.25612). The bound here is weaker; it was made without that work and by another method.

## Reduction (theorem, tested in `redchk.py 8`: 644 of 648 random feasible points checked against it, the other 4 only had closed loops without feed outside the ranges)
Feed 100 with a=6; five tanks with outlet (a_k,b_k,...), flow F_k <= 1000, volume V_k <= 10000. Rates a' = -(a^2+.6a), b' = a^2-.6b-.1b^2, c' = .6b. The product must have a = 0.3.
Per unit of feed the objective is .6 sum b_k V_k. Tanks without feed are dropped, 0 <= a <= 6, 0 <= b <= phi(a) with phi the plug-flow curve (`phi.py`), numbering a_1 >= ... >= a_5.

## Certificate for a box of levels a_k and outlets b_k (`boxb.py`, header)
Values V_k(a,b), quadratic in b, one per tank, slopes p(y) for every outlet y, and a multiplier for the product condition. Conditions: V_i(x)-V_k(y)-p(y).(x-y) >= -eps_k for every stream x that can enter tank k; p(y).r(y) + .6 b <= nu_k; V_k(y) >= product value. Then value <= V_0 + 10 sum eps_k + 100 sum nu_k + eps_g, for every way to connect the tanks.
Conditions are checked at the corners of a grid with remainder terms for the inside of the cells; the bound is recomputed from the certificate.

## Files
- `phi.py`, `boxb.py`: limit curve, certificate. `bb6.py`: cover of all sorted tuples of levels, split in levels and, where that is not enough, in the outlets b (state in `runs/`).
- `cert5.py`: second program: checks that the tree covers everything, solves every closed box again, judges the certificate with its own code, also at random points inside the cells.
- `ctl8.py`: controls. `snd8.py`: random networks with product a = 0.3 against the bound of a box around them (`snd.py` of ex8_3_7 has the wrong sign in its product term for this case, so do not use it here).

## Commands (in this folder, after `get_data.py` in the main folder; Python with numpy, scipy, highspy, casadi)
    mkdir -p runs; gunzip -c bb6_340.pkl.gz > runs/bb6_340.pkl
    for p in 0 1 2 3; do python cert5.py runs/bb6_340.pkl 1 40000 $p 4 > cert8_$p.log & done; wait      # each must end with ALL PASSED; continues after a stop
    python ctl8.py runs/bb6_340.pkl 80 1
    python snd8.py 180 11
    python redchk.py 8 40 1
    python bb6.py 80000 4 0.049098 _340     # makes the cover from nothing (many hours); the number is the limit: 3.25611909*(1+.9*0.049098) = 3.40

The cover was made while grid and split rules were being improved, so a new run gives another tree.

Time limit: `boxb.py` stops an LP after 900 s, because one LP was seen to hang. In the runs logged here the limit was 60 s; a repeat showed that on a busy machine this makes good boxes look failed, and that they pass when solved alone.

## Evidence label
Numeric with recomputed certificates: double precision, HiGHS proposes, bounds are recomputed from the certificate values. Not exact arithmetic.
