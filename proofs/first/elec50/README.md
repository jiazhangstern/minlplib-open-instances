# elec50 and elec25

| | elec50 | elec25 |
|---|---|---|
| lower bound | 1055.081700 | 243.742927 |
| best known point (from the library) | 1055.182315 | 243.8127603 |
| relative gap | 9.54e-5, closed at the 1e-4 limit, with a small margin | 2.86e-4, NOT closed |

**Evidence.** Numeric: every triple of points is covered by an interpolation bound with an error allowance, in ordinary double precision, not interval arithmetic. For both instances the library page already lists a LINDO bound equal to the best value, without a certificate that can be checked. So `elec50` is counted with the instances already closed in the library. What is new here is a certificate that anyone can check.

**Method.** Three-point semidefinite bound (Bachoc-Vallentin, Cohn-Woo), as in `../elec200/`: a function g of three points with g <= sum of the three inverse distances for every triple, whose sum over all triples of N points has a known lower bound. Kernels of degree 28 and a pair series of degree 60 for 50 points; degrees 18 and 50 for 25 points. The matrices are stored as factors (F = G G'), so they are positive semidefinite by construction.

## Check the certificates

Run from this folder (needs numpy, scipy, numba):

    python -W ignore work/tp3check.py certificates/c50_28.npz 1.1e-5 2
    python -W ignore work/tp3check.py certificates/c25_18.npz 2e-6 2
    python -W ignore work/tp3id.py certificates/c50_28.npz random 3
    python -W ignore own_el.py certificates/c50_28.npz 1.1e-5 0 4
    python -W ignore own_el.py certificates/c25_18.npz 2e-6 0 3
    python -W ignore work/tp3check.py certificates/ctl50.npz 1.1e-5 1 8,9

1. `tp3check.py` proves the inequality for all triples. Expected last lines: `PROVED: energy of 50 points >= 1055.081700` and `PROVED: energy of 25 points >= 243.742927`; a few minutes each.
2. `tp3id.py` tests the constant of the bound as an identity on whole sets of points. Expected: `IDENTITY OK`.
3. `own_el.py CERTIFICATE EPS PART PARTS` is a second proof run that shares no code with `tp3check.py`. Parts `0 4` to `3 4` (50 points) and `0 3` to `2 3` (25 points) cover all triples; each must end with `ALL PROVED`, about a minute each.
4. The last command is a control: the certificate scaled above the best energy must NOT be proved.

`tp3check_alt.py` is the first program with smaller blocks and higher degree. `checks/` has the logs, `checks/second_machine/` those from another computer. `tp3g.py`, `tp3mixs.py` and `tp3cert.py` made the certificates.

Not proved: that the points are optimal; only that no arrangement has an energy below the bounds.
