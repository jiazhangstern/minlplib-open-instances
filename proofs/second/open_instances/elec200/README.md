# elec200

**Claimed.** The energy of any 200 points on the unit sphere is at least 18436.434149 (class "numeric"). Best point 18438.842717530, relative gap 1.306e-4, so the instance is not closed.

**Method.** Three-point semidefinite bound (Bachoc-Vallentin, Cohn-Woo) with kernels of degree 24: a function g of three points with g <= sum of the three inverse distances for every triple, whose sum over all triples of 200 points has a known lower bound. The matrices are stored as factors (F = G G'), so they are positive semidefinite by construction.

## Check the certificate

    python -W ignore work/tp3check.py certificates/cert200_24.npz 1e-6 3
    python -W ignore work/tp3sum.py certificates/cert200_24.npz work/sol/elec200.sol

1. `tp3check.py CERTIFICATE EPS PROCESSES` proves the inequality for g for all triples, not on a sample: Chebyshev interpolation with an error bound on 8,492 blocks, then subdivision. Expected last line: `cells not proved 0 PROVED: energy of 200 points >= 18436.434149`; about 2 to 5 minutes with 3 processes. Log of the original run: end of `runs/mix24d.log`.
2. `tp3sum.py` tests the constant of the bound on four whole sets of 200 points; it evaluates g directly from the definition. All four sums must be at least 18436.4526.

## Produce the certificate again

    TP3CAP=16 TP3TOL=1e-6 python -W ignore work/tp3g.py 200 70 24 9 1.4
    python -W ignore work/tp3mix2.py 200 70 24 1.1 6 work/mix24d.npz work/tp3g_200_70_24_all.npz
    python work/tp3cert.py work/mix24d.npz 200 70 24 certificates/cert200_24.npz

The recorded certificate is a weighted average of two rounds of the search, stored in `work/tp3g_200_70_24_all.npz`. The search was run in several stages (`runs/tp3g_200_24.log`, `24c`, `24d`), each started from the state of the one before; the large state files are not included, so a new search gives a slightly different certificate.

## Point

    cc -O3 -ffast-math -mcpu=native work/el.c -o el -lm
    ./el 1 45 work/el_1.txt        # seed, seconds, output
    python work/elw.py             # writes work/sol/elec200.sol

Seeds 1 and 2 give the same energy (`runs/el_1.log`, `runs/el_2.log`).

## What is not proved

- The check uses ordinary double precision with an allowance for rounding, not interval arithmetic.
- That the point is optimal. As far as we recall, published tables for the Thomson problem list this same energy, so the point improves the library list only.
- A run with degree 44 was still going when this folder was made; nothing from it is claimed.
