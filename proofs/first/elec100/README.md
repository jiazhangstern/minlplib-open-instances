# elec100

| | |
|---|---|
| lower bound | 4447.911281 |
| best known point (from the library) | 4448.350634 |
| relative gap | 9.88e-5, closed at the 1e-4 limit, with a small margin |

**Evidence.** Numeric: every triple of points is covered by an interpolation bound with an error allowance, in ordinary double precision, not interval arithmetic. The library page already lists a solver bound (4448.350577) that closes the instance, without a certificate that can be checked. So `elec100` is counted with the instances already closed in the library. What is new here is a certificate that anyone can check.

**Method.** Three-point semidefinite bound, as in `../elec50/README.md`, with kernels of degree 34 and a pair series of degree 70. The programs are those of `../elec50/`.

## Check the certificate

Run from the folder `../elec50` (needs numpy, scipy, numba):

    TP3CMIN=2e-5 python -W ignore work/tp3check.py ../elec100/certificates/c100_34m.npz 4e-6 2
    python -W ignore own_el.py ../elec100/certificates/c100_34m.npz 4e-6 0 4
    python -W ignore work/tp3id.py ../elec100/certificates/c100_34m.npz random 3
    TP3CMIN=2e-5 python -W ignore work/tp3check.py ../elec100/certificates/ctl100.npz 4e-6 1 10,11

1. `tp3check.py` proves the inequality for all triples. Expected last line: `PROVED: energy of 100 points >= 4447.911281`; 6 to 15 minutes.
2. `own_el.py` is a second proof run that shares no code with `tp3check.py`. Parts `0 4` to `3 4` cover all triples; each must end with `ALL PROVED`, about two minutes each.
3. `tp3id.py` tests the constant of the bound as an identity on whole sets of points. Expected: `IDENTITY OK`.
4. The last command is a control: the certificate scaled above the best energy must NOT be proved.

`TP3CMIN=2e-5` makes the smallest cell smaller. It is needed because the inequality is tightest in one narrow spot (sides 11.248 and 11.248 degrees, angle 117.23 degrees; slack -3.79e-6 where -4e-6 is allowed). A smaller limit means more work; it cannot let a wrong bound pass.

`checks/` has the logs, `checks/second_machine/` those from another computer, among them the refusal of a first certificate that was violated in that narrow spot.

Not proved: that the point is optimal; only that no arrangement has an energy below the bound.
