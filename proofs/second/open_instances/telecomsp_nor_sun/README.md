# telecomsp_nor_sun

**Claimed.** Every feasible point costs at least 172021.542 (class "rigorous": integer arithmetic). Best point 173601.2, violation 0. Relative gap 9.2e-3, so the instance is not closed.

**Method.** Lagrangian relaxation of the link-failure capacity rows, with multipliers pi[a,e] >= 0 whose sum over e is at most the cost of arc a. Each of the 156 demands then separates into a cheapest pair of link-disjoint working and backup paths, solved exactly by best-first enumeration of the working paths and Dijkstra for the backup path.

## Check the bound

The model files and the library's point files (`telecomsp_nor_sun.p1.sol`, ...) must be in `data/minlplib/` as described in the common README; `tel.py` stops without the point files.

    python work/tel.py       # reads the model, writes work/tel.pkl (40 MB)
    python work/telx.py      # writes the network data work/tel.txt; asserts the form of every row
    python work/telver.py    # recomputes the bound in integers from certificates/tel_pi_d.bin

Expected: `exact Lagrangian bound 172021.542...` and `all stored solutions above the bound: True`. About one minute in all. `telver.py` is written independently of the program that found the multipliers. `certificates/tel_pi_d.bin` holds the 102 x 51 multipliers (double precision; rounded down to multiples of 2^-20 before use).

## Find multipliers and points again

    clang++ -O3 -mcpu=native -std=c++17 -o tellag work/tellag.cpp
    ./tellag 70 2 .05 none 200 .85 work/tel_pi_a.bin                                     # runs/tellag_a.log
    ./tellag 45 4 .01 work/tel_pi_a.bin 150 .85 work/tel_pi_d.bin work/tel_cols.txt      # final multipliers
    clang++ -O3 -mcpu=native -std=c++17 -o tels work/tels.cpp
    ./tels 60 1 100 5                                                                     # runs/tels_1.log, 173601.2
    python work/wr_tel.py work/tel_best_1.txt                                             # writes the point
    python work/telmip.py SECONDS THREADS 20 1 work/tel_best_1.txt                        # restricted integer program

The log of the final `tellag` run was not kept; its multipliers are the certificate. The restricted integer program (`runs/telmip1.log`) uses only the path pairs collected by `tellag`, so its own bound is not valid for the model; it found no better point.

## What is not proved

- That the point is optimal.
- The translation of the model into network data is checked by the assertions in `telx.py` and by evaluating stored points in the original model; it is not a formal proof.
