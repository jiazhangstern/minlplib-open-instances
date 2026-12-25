# waterund01, waterund17, waterund18: bounds equal to the best known points

| instance | lower bound | best known point |
|---|---|---|
| waterund01 | 86.83333333 | 86.83333333 |
| waterund17 | 157.09444367 | 157.0944444 |
| waterund18 | 238.73333313 | 238.7333333 |

One linear program closes each instance. The library already lists closing bounds of other solvers for all three.

**Relaxation.** The total water network in origin ("tracer") form: every unit outlet is written as a mix of the fresh waters, the sources and the loads. Products are replaced by McCormick rows over the ranges in the model file. Flows of a unit into itself are dropped, which changes no outlet and no cost.

**Proof.** `z/rootcert.py` solves the linear program, does not use the solver's value, and computes the bound again from the row multipliers in exact rational arithmetic. The model data are read in double precision, and that the relaxation contains every feasible point is a derivation, not a computation; hence class F.

**Check.** `z/randchk.py` puts random feasible points of the original model into every row of the relaxation: on the second computer 59, 60 and 58 points, and none violates a row (`logs/`).

**Commands** (in this folder, after `get_data.py` in the main folder):

    mkdir -p runs/w2
    PYTHONPATH=. python z/rootcert.py waterund01
    PYTHONPATH=. python z/randchk.py waterund01 60 77

`z/wtg.py` is the version of `programs/z/wtg.py` with one addition, needed for `waterund01` only: pure fresh water has no term in the contaminant rows, so its target is read from the flow balance.
