# arki0002: lower bound 0.871429 (library and earlier work: 0)

Best point 0.9511230008 (unchanged). Relative gap now 8.4e-2; **not closed**.

**Structure.** The model has 480 free parameters (240 in [0,1], 240 in [-1,0]). It splits into two halves. In each half, 76 outputs are sums of 6 terms tanh((p_i+n_j)/2), one from each of 6 interchangeable pieces. A piece has 20 p's, 20 n's and the same 76-edge graph.

**Bound.** For any weights w, (y-t)^2 >= w (y-t) - w^2/4. So a half costs at least -sum w^2/4 - w.t + 6 m(w), where m(w) is the minimum of sum w_e tanh((p_i+n_j)/2) over one piece. The weights come from pricing (`ark_cg4.py`); the bound holds for any weights.

**Piece minimum (`pbb2.cpp`).** Branch and bound over boxes of the 40 parameters. Every box has a grid of at most 17 points per variable; the edge tables are lowered by a curvature term, so that the best grid point is never above the true minimum (independent random rounding to grid neighbours, see the header). The grid problem is bounded by one pass of chain messages, a bound that holds for arbitrary messages. Proved: m >= -0.0636 (half 0, 11,097 nodes) and m >= -0.0710 (half 1, 8,251 nodes), 10 s each.

**Evidence class: numeric.** Single precision arithmetic with a margin of 1e-5 on every piece minimum, no interval arithmetic.

**Checks.** The branch and bound was repeated on a second computer in double precision without `-ffast-math`, with the same result. `check.py` recomputes the constants in rational arithmetic and tests the whole chain on 300 feasible points of the original model. `pbbtest.cpp` compares the node bound with good points in random boxes (it was never above one). Control: targets above the best known piece value (-0.0619087 and -0.0694986), such as -0.0619 and -0.0694, were not proved.

**Limit of the method.** The best this pricing can give is about 0.8906 (0.3420 + 0.5485). Beyond that one must branch on the six pieces of a half separately (240 parameters).

    g++ -O3 -march=native -ffast-math -o pbb2 pbb2.cpp; g++ -O3 -march=native -ffast-math -o pbbtest pbbtest.cpp
    ./pbb2 w0.txt -0.0636 100 0 1; ./pbb2 w1.txt -0.0710 100 0 1
    python check.py -0.0636 -0.0710
    ./pbbtest w0.txt 2 40; ./pbbtest w1.txt 2 40
