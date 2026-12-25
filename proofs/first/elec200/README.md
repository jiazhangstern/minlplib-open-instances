# elec200

**Claimed.** The energy of any 200 points on the unit sphere is at least 18437.139422 (evidence: numeric). Best point 18438.842717530, relative gap 9.238e-05, so the instance is closed at the 1e-4 limit, with a small margin.

**Method.** Three-point semidefinite bound (Bachoc-Vallentin, Cohn-Woo) with kernels of degree 44: a function g of three points with g <= sum of the three inverse distances for every triple, whose sum over all triples of 200 points has a known lower bound B. The matrices are stored as factors (F = G G'), so they are positive semidefinite by construction.

## Check the certificate

Run from this folder:

    TP3CMIN=1e-5 python -W ignore work/tp3check.py certificates/cert200_44.npz 2e-7 5
    TP3CMIN=1e-5 python -W ignore work/tp3check_alt.py certificates/cert200_44.npz 2e-7 5
    python -W ignore work/tp3id.py certificates/cert200_44.npz work/el_1.txt 3
    python -W ignore work/tp3sum.py certificates/cert200_44.npz work/sol/elec200.sol
    python -W ignore work/tp3ind.py certificates/cert200_44.npz 2e-7 1 11
    python work/check_point.py elec200

1. `tp3check.py CERTIFICATE EPS PROCESSES` proves the inequality for g for all triples, not on a sample: Chebyshev interpolation with an error bound on 13,206 blocks, then subdivision. Expected last line: `cells not proved 0 PROVED: energy of 200 points >= 18437.139422`; 2 to 4 minutes with 5 processes. `TP3CMIN` is the cell size at which the program gives up on an undecided cell; it cannot make a wrong bound pass. This is the check the claim rests on.
2. `tp3check_alt.py` is the same program with smaller blocks (4 instead of 6 degrees) and higher interpolation degree (25 instead of 20, 9 instead of 8 after truncation). Same expected result; 12 to 15 minutes.
3. `tp3id.py` tests the constant B as an identity: for any 200 points, the sum of g over all triples divided by 198 equals B plus two sums of squares. It shares no code with the other programs. Expected: `IDENTITY OK`, differences around 1e-11; a few seconds.
4. `tp3sum.py` adds g over all triples of four whole sets of 200 points, directly from the definition. All four sums must be at least B.
5. `tp3ind.py` is a separate evaluation (scipy functions, points on the sphere): a million random triples, then a local search from the worst ones. Expected: `OK`; 5 to 12 minutes. The last number is the random seed; 11, 12 and 13 were run.
6. `check_point.py` evaluates the point on the model. It needs the library's file `elec200.nl`; run `get_data.py` in the main folder first.

The logs of these runs are in `checks/`.

7. `own_el.py CERTIFICATE EPS PART PARTS` is a second proof run that shares no code with the programs above: own evaluation of g, smaller blocks, and cells bounded by Bernstein coefficients instead of Chebyshev sums. The four parts `0 4` to `3 4` together cover all triples; each must end with `ALL PROVED` (3 to 6 minutes each). With `EPS` set to -3e-6, a claim that is too high, part `9 24` ends with `OPEN`, as it must.

`checks/second_machine/` has the logs of `tp3check.py`, `tp3id.py` and `own_el.py` from another computer.

## Produce the certificate again

    python -W ignore work/tp3mix2.py 200 110 44 1.1 6 work/mix.npz inputs/i/tp3g_200_110_44_all.npz inputs/h4/tp3g_200_110_44_all.npz inputs/in/tp3g_200_70_24_all.npz inputs/in/tp3g_200_85_30_all.npz inputs/in/tp3g_200_95_38_all.npz
    python work/tp3cert.py work/mix.npz 200 110 44 certificates/cert200_44.npz

About 6 minutes. The certificate is a weighted average of solutions from several rounds of the search and of lower degrees; the solutions are stored in `inputs/`. In `inputs/i` are the rounds of `tp3i.py`, in `inputs/h4` those of the earlier program `tp3h.py`, in `inputs/in` those of degree 24, 30 and 38 (`tp3g.py`). The weights are printed in `runs/mix.log`.

The search itself (degree 44: about 20 GB of memory, 1 to 1.5 hours per round):

    NUMBA_NUM_THREADS=8 VECLIB_MAXIMUM_THREADS=8 TP3GPU=0 TP3CAP=14 TP3TOL=2e-6 TP3TS='(2e-6,)*7' python -W ignore work/tp3i.py 200 110 44 25 1.1 START.npz

Its start file (188,544 constraints, built by `work/start44i.py` from the rounds before) is not included, and the search went through several stages, so a new search gives a slightly different certificate.

## Point

    cc -O3 -ffast-math -mcpu=native work/el.c -o el -lm
    ./el 1 45 work/el_1.txt        # seed, seconds, output
    python work/elw.py             # writes work/sol/elec200.sol

Seeds 1 and 2 give the same energy (`runs/el_1.log`, `runs/el_2.log`).

## What is not proved

- Both proof runs use ordinary double precision with an allowance for rounding, not interval arithmetic.
- That the point is optimal; it is within the stated gap. As far as we recall, published tables for the Thomson problem list this same energy, so the point improves the library list only.
- The gap to the value listed in MINLPLib (18438.87685) would be 9.424e-05, so the closure does not depend on the better point found here.
- Two web searches found no earlier proof of a bound this close for 200 points; that is not an exhaustive search.

## Versions

Python 3.12.14, numpy 2.5.5, scipy 1.18.1, numba 0.68.1, mlx (graphics processor, only for the search and the combination) 0.33.0; Apple clang 21.0.0; macOS 26 on an Apple M5 Pro (18 cores).
