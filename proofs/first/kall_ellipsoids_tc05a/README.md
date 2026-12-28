# kall_ellipsoids_tc05a: lower bound 32.39 (numeric), better point 38.3353468851, not closed

The programs run in this folder, after `get_data.py` in the main folder. Compilers without `bits/stdc++.h` need that header.

Volume 38.3353468851; earlier best point 38.3355759754 (public results), library 39.39785491. Box 4.30449007 x 3.98808863 x 2.23312424.
## Lower bound 32.39 (was 31.9; gap now 15.5 % of the point)

Every packing contains ellipsoids 1 and 2 (semi-axes 1, 1.5, 2 and 0.7, 1, 1.5). `tri.cpp` shows by branch and bound that these two do not fit into a box of volume 32.39.

- Symmetry: sides sorted, centre of ellipsoid 1 in the lower half of the box. Every side is at least 2. Rotations as (1,x,y,z) with |x|,|y|,|z| at most 1 (possible up to the half turns that map an ellipsoid to itself). Normal of the separating plane on the faces of a cube.
- A cell holds ranges for sides, rotations, normal and centre difference. Its bound is a linear program with secants of log(side) and touching points of the ellipsoids; the error of turning a body inside the cell is bounded to second order.
- A cell is excluded only by a bound recomputed from the dual values (`Node::safe`), so a wrong solver answer cannot exclude it. Ordinary floating point with small allowances, NOT interval arithmetic: evidence numeric.
- Results: 1.06e8 cells, 0 open (`logs/tri3239.txt`); repeat with another branching rule, 5.7e7 cells, 0 open (`logs/tri3239_repeat.txt`).
- Second computer (Mac, ARM; `logs/second_computer/`): a third run with `TRIW=0.3`, 5.08e7 cells, 0 open; 35 packings kept with both rules.
- Tests: 112 real packings, each against a target 0.01 % above its own volume, both rules: none excluded (`logs/probe.txt`). Packings of volume 32.400 are kept at the target 32.406, so a target beyond the two-body optimum is not proved.
- With the inner ball of ellipsoid 3 added, the target 33 was stopped after 4.9e7 cells with 0.7 % done: not proved.

    g++ -O3 -march=native -std=c++17 -o tri tri.cpp -lpthread
    ./tri run 32.39 0 a.bin 4 400000               # about 1 to 2 hours, continues from a.bin; ends with "END PROVED"
    TRIW=0.1 ./tri run 32.39 0 b.bin 4 400000      # repeat with another branching rule
    python genpack.py 2 60 1 34 p.txt; ./tri probe 34 0 p.txt      # run genpack.py next to sub.py

## Point

No proof of optimality.

- `ellpack.py`: multistart local search over packings with a separating plane per pair; four seeds of 540 s end at the same volume (`ell5.pkl`). Numeric evidence only.
- `ipell.py`: ipopt on the original model, started from the earlier best point, reaches the same volume; this is the recorded point, violation 3.6e-14.
- `ellcheck.py`: semi-axes, walls and all ten pairs without the equations of the model (`logs/ellcheck.txt`).
- `sub.py`: smallest boxes for some of the bodies (numeric, no bounds): ellipsoids 1 and 2: 32.400; with 3 as its inner ball: 34.852; 1 to 3: 35.641; 1 to 4: 38.224; ellipsoid 1 with inner balls of 2 to 5: 30.661. So a proof with two bodies cannot pass 32.4, one with an inner ball of the third cannot pass 34.9.

    python ipell.py ../../../solutions/points/kall_ellipsoids_tc05a.sol x.npy
    python ellcheck.py ../../../solutions/points/kall_ellipsoids_tc05a.sol
