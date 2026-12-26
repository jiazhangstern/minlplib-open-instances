# popdynm200

| | |
|---|---|
| lower bound | 19744.5696 |
| best known point (from the library) | 19746.529647, violation 9.7e-11 |
| relative gap | 9.93e-5 |
| evidence | validated: ball arithmetic and proved rounding bounds |

The library lists the lower bound 0.

## The proof

The argument is the one of `../popdynm100/README.md` with 200 elements (h = 0.05): nine certificates with the same v, case A for rates with tau <= 28/32 in all stages and case Bj for "stage j is the first one with tau >= 28/32". Every choice of rates belongs to one of the nine cases, and the objective is at least 1e5 v.

Two things are finer than for 100 elements:

1. Near tau = 1 the remainder of the Taylor expansion is also bounded on small circles around the centre of each box, because the powers over 200 elements are too large on the circles of the table.
2. The certificate of case B1 leaves little room near tau = 1, theta = 1 (smallest eigenvalue about 4e-8, entries up to 1e3). The leading products are therefore computed without rounding, and the constants of the discretisation are taken exactly as they stand in the model file. `pq/two/consts.py` compares them with the file in arithmetic with 60 digits.

## Files

| file | purpose |
|---|---|
| `cert/CASE.npz` | the nine certificates: matrices F_1 to F_7 with Q_s(x) = (1,x) F_s (1,x)', and v; all numbers are doubles and are taken as exact |
| `pq/two/prove2.py`, `pq/two/boxw.py`, `pq/disc200.json` | the proof |
| `boxes/CASE.json` | the boxes of the finished proof |
| `pq/two/complete.py` | the nine cases together: hashes, same v, all pieces present, exact covering, every pattern of rates has a case |
| `pq/two/nanchk.py` | the bounds used by the proof contain no undefined numbers |
| `pq/two/control.py` | wrong certificates must be rejected |
| `pq/second200.py` | second check, shares no code with the first |
| `pq/e2e200.py`, `pq/two/consts.py`, `pq/pq.py` | comparison with the original model file |
| `logs/` | output of the runs |

## Run

From this folder:

    mkdir -p new
    python pq/two/boxw.py cert/A.npz table                                         # writes pq/disc200.json
    for c in A B1 B2 B3 B4 B5 B6 B7 B8; do python pq/two/prove2.py cert/$c.npz $c new/$c.json 4; done     # about three hours with four processes
    python pq/two/nanchk.py cert/A.npz new/*.json
    python pq/two/complete.py cert 200
    python pq/two/control.py cert/A.npz
    python pq/e2e200.py cert PATH/popdynm200.nl 36
    python pq/two/consts.py PATH/popdynm200.nl 6 cert/B1.npz

## What was checked

1. **Proof.** All pieces of all nine cases are proved, on two computers. The logs `logs/prove_*.log` are from the second computer: all nine cases with the final program, from a fresh copy of this folder.
2. **Completeness.** `logs/complete.txt`.
3. **Second check.** In ball arithmetic, but only on a small sample: nine groups of boxes of case B1 (`logs/second_B1_from7.log`); no failure. A full run would take far too long.
4. **Original model.** For 36 random choices of the rates, four in each case, the original file is solved for the counts. Its objective equals the bound plus the sum of the eight expressions up to a relative error of about 4e-13, and every expression is positive (`logs/e2e.log`). This is a numerical test of the reduction, not a proof.
5. **Controls.** With v above the best known value, or with one observation changed by 2%, the program rejects the certificate (`logs/control.txt`).

## How the certificates were found

By a semidefinite program on a finite set of points, as for `popdynm50`, with the part of Q outside the chosen curve shapes measured in a weaker norm. This part is floating point and does not matter for the proof.
