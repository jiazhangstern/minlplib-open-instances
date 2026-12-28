# arki0002: bound 0.8854484 (before: 0.871429; library: 0) and point 0.9211058917 (before: 0.951123)

Relative gap now 3.9e-2 (before 8.4e-2); **not closed**. Point: `arki0002.sol`, violation 2.2e-16.

**Structure.** The model has 480 free parameters (240 in [0,1], 240 in [-1,0]). It splits into two halves. In each half, 76 outputs are sums of 6 terms tanh((p_i+n_j)/2), one from each of 6 interchangeable pieces. A piece has 20 p's, 20 n's and the same 76-edge graph.

**Bound.** For any weights w, (y-t)^2 >= w (y-t) - w^2/4. So a half costs at least -sum w^2/4 - w.t + 6 m(w), where m(w) is the minimum of sum w_e tanh((p_i+n_j)/2) over one piece. The bound holds for any weights; the ones here come from `price.py`.

**Piece minimum (`pbb3.cpp`).** Branch and bound over boxes of the 40 parameters. Every box has a grid of at most 17 points per variable; the edge tables are lowered by a curvature term, so that the best grid point is never above the true minimum (independent random rounding to grid neighbours, see the header). The grid problem is bounded by one pass of chain messages, a bound that holds for arbitrary messages. New against the earlier `pbb2.cpp`: it splits wide variables first (the old rule kept halving a few variables down to width 1/256), drops boxes that violate the first or second order conditions of a minimiser, and stops with the point when it finds one below the target. Proved: m >= -0.0622142 (half 0, 550371 boxes, 3 min) and m >= -0.0698404 (half 1, 74797 boxes, 40 s).

**What rests on the conditions of a minimiser.** Half 1 is proved without them too (`logs/without_conditions1.log`). Half 0 at this target is proved only with them: the run without them stopped at its limit of 3000 s with 59 % of the search space finished and no point below the target found (`logs/without_conditions0.log`). Without them for both halves the bound 0.8830754 holds: `earlier/` has those weights, with targets -0.0623934 and -0.0700400. `redtest.cpp` tests the conditions: 240000 random boxes around 1200 local minimisers, no minimiser lost. (Points with a residual above 1e-9 must not be used in that test: the curvature is near 1e-6, so they can be far from the minimiser and are then rightly dropped.)

**Weights (`price.py`).** A quadratic program over known piece points gives weights; local solves and `pbb3` return points below the present minimum, which become new columns, or `pbb3` proves the minimum.

**Point (`pt.py`, `pt2.py`, `asm.py`).** Six pieces are drawn from the columns of the relaxation and optimised together, then annealing exchanges one or two pieces. Halves: 0.3575384 and 0.5635675. Numeric search, no proof of optimality. Half 0 came once; 0.3576590 came in 5 of 8 long runs.

**Evidence class: numeric.** Single precision arithmetic with a margin of 1e-5 on every piece minimum, no interval arithmetic.

**Checks.** On a second computer both piece minima were proved again in double precision without `-ffast-math` (`logs/second_computer/`). `check.py` recomputes the constants in rational arithmetic and tests the whole chain on 300 feasible points of the original model. `pbbtest.cpp` compares the node bound with good points in random boxes (it was never above one). Control: targets above the true minimum (-0.0618 and -0.0694) are refuted by explicit points.

**Limit of the method.** The relaxation (six times the convex hull of one piece) converges to 0.34098 + 0.54810 = 0.88908 (numeric). The value 0.8906 given here earlier was wrong: it used piece minima from local search, and `pbb3` found lower ones (for the old weights -0.0630927 instead of -0.0619087, and -0.0702858 instead of -0.0694986). The old bound 0.871429 itself was valid. Beyond 0.889 one must branch, for instance on the number of pieces with a parameter above a threshold; `cnt.py` estimates 0.001 to 0.01 per branch, so closing needs very many branches.

    # run get_data.py in the main folder first
    g++ -O3 -march=native -ffast-math -o pbb3 pbb3.cpp; g++ -O3 -march=native -ffast-math -o pbbtest pbbtest.cpp
    ./pbb3 w0.txt -0.0622142 300 0 1; ./pbb3 w1.txt -0.0698404 300 0 1        # both must end with PROVED
    python check.py -0.0622142 -0.0698404
    ./pbbtest w0.txt 5 40; ./pbbtest w1.txt 5 40
    mkdir -p runs; python price.py 0 3400 0.0005; python price.py 1 3400 0.0005      # weights from nothing (numba, clarabel)
    g++ -O3 -march=native -ffast-math -w -o redtest redtest.cpp; ./redtest w0.txt 1 600; ./redtest w1.txt 2 600
    python price.py 0 20000 0.0003 900; python price.py 1 20000 0.0003 900            # sharper weights, goes on from runs/pr<half>.npz
    python pt2.py 0 3000 100 2000; python pt2.py 1 3400 201 40000; python asm.py runs/best_point      # points
