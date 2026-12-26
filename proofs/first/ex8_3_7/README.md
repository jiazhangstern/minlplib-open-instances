# ex8_3_7: at most five stirred tanks, van de Vusse kinetics, largest ratio b/d

**Result: every network has -b/d >= -1.2327301279 (T = 1.2326191910851847*(1+0.9e-4)); best point -1.2326191911; relative gap 9.0e-5, closed.** **Solved before:** A. Alviz-Meza gives a proof in a preprint ([doi 10.5281/zenodo.25612325](https://doi.org/10.5281/zenodo.25612325), 24 December 2026, not peer reviewed), and a public log of BARON 25.12.10 reports the instance as solved at tolerance 1e-4 ([GEAR](https://github.com/Verified-Intelligence/GEAR), `logs/baron.tar.xz`, October 2026). We have checked neither. The proof here was found independently.

Cover: 792 start boxes, 18647 closed boxes, of which 2441 hold no sorted tuple and 16206 have a certificate. All 16206 were solved again and judged by `cert5.py` on two computers (`logs/first_machine`, `logs/second_machine`): largest bound 0.73963779, limit 0.73963808, no fault in the coverage, none failed.

Controls (`logs/ctl7.log`): bounds of boxes around the best levels stay at least 2.3e-5 above the value of the stored network; with a target 0.9e-4 beyond the best value none of them closes; damaged certificates were all rejected. `snd.py`: 148 random networks, none above the bound of its box (smallest distance 2.5e-2, so not a sharp test). `redchk.py`: 408 feasible points of the model agree with the reduction; tanks outside the ranges were only loops without feed.

## Reduction (theorem, tested in `redchk.py`)
Feed 100 with a=6 (and b=0, d=.6); five tanks with outlet (a_k,b_k,...), flow F_k <= 1000, volume V_k <= 10000 (limits of the model). Rates a' = -(a^2+.6a), b' = .5a^2-.6b-.1b^2, d' = .6a.
Per unit of feed: flow at most 10, volume at most 100, product b_out = average of the b_k, and d_out = .6 + .6 sum a_k V_k.
The model minimises -b_out/d_out. So the bound -T holds if b_out - T d_out <= 0 for every network, that is, if the largest value of b_out - .6 T sum a_k V_k is at most .6 T.

- Tanks that no feed reaches form closed loops: the balance gives sum V a (a+.6) = 0, so they do nothing, pass nothing on, and are dropped.
- Every other tank has 0 <= a <= 6 and 0 <= b <= phi(a), with phi the plug-flow curve from the feed (`phi.py`, proof in its header).
- The tanks can be numbered so that a_1 >= ... >= a_5.

## Certificate for a box of levels (`boxlp.py`, header)
Values V_k(a,b), quadratic in b, one per tank, and slopes p(y) for every outlet y. Conditions: V_i(x) - V_k(y) - p(y).(x-y) >= -eps_k for every stream x that can enter tank k; p(y).r(y) <= cost(y) + nu_k; V_k(y) >= product value.
Multiplying by the flows and volumes and adding up gives: value <= V_0 + 10 sum eps_k + 100 sum nu_k + eps_g. No assumption on the way the tanks are connected.
The conditions are checked at the corners of a grid in (a_k,b_k) with terms for the inside of the cells. The bound is recomputed from the certificate; the LP solver only proposes it.

## Files
- `phi.py`, `boxlp.py`: limit curve, certificate. `bb5.py`: cover of all sorted level tuples (tree of halves, state in `runs/`). `fold.py`: undo splits that are too deep.
- `cert5.py`: second program: checks that the tree covers everything, solves every closed box again and judges the certificate with its own code, also at random points inside the cells.
- `snd.py`: random networks against the bound of a box around them. `redchk.py`: the reduction on feasible points of the original model. The best point is `solutions/points/ex8_3_7.sol`.

## Commands (from this folder; Python with numpy, scipy, highspy, casadi; `get_data.py` in the main folder fetches the models)
    mkdir -p runs; gunzip -c bb5_7.pkl.gz > runs/bb5_7.pkl
    python phi.py
    python redchk.py 7 40 1
    for p in 0 1 2 3; do python cert5.py runs/bb5_7.pkl 1 40000 $p 4 > cert5_7_$p.log & done; wait     # 1.9 hours; each must end with ALL PASSED; continues after a stop
    python ctl7.py 90 1
    python snd.py 7 boxlp 60 11
    python bb5.py 7 40000 4 1e-4 new       # makes the cover from nothing (many hours)
`cert5.py` takes only the tree of boxes from the file, not the certificates: it makes them again. The cover was made while grid and split rules were being improved, so a new run gives another tree.

## Evidence label
Numeric with recomputed certificates: double precision, HiGHS proposes, bounds are recomputed from the certificate values. Not exact arithmetic.
