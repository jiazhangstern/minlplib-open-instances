# popdynm100

| | |
|---|---|
| lower bound | 19744.5686 |
| best known point (from the library) | 19746.528602, violation 9.5e-11 |
| relative gap | 9.93e-5 |
| evidence | validated: ball arithmetic and proved rounding bounds |

The library lists the lower bound 0.

## The proof

It extends the proof for 50 elements, see `../popdynm50/README.md` for the model and the notation. A chain of eight stages has exit rates k_s = g_s + m_s and passes on the share theta_s = g_s / k_s. A certificate is a number v and quadratic functions Q_1, ..., Q_7 of the outflow of a stage such that

    |counts - observations|^2 + Q_s(x_out) - Q_(s-1)(x_in) >= 0        (Q_0 = v, Q_8 = 0)

for all inflows, initial counts and rates. In the sum over the stages the Q cancel, so the objective is at least 1e5 v.

With tau = k h / (1 + k h), h = 0.1, a stage with a very large k behaves like one with the rate 12 / (k h^2), because the discretisation hardly damps. This gives a second group of local optima (best value found: 21786.20), and one Q per stage did not separate it from the optimum. So there are nine certificates with the same v:

- A: all stages have tau <= 28/32;
- Bj, j = 1 to 8: stage j is the first one with tau >= 28/32. Stages before j have tau <= 28/32, stages after j are free.

Every choice of rates belongs to one of the nine cases.

## Files

| file | purpose |
|---|---|
| `cert/CASE.npz` | the nine certificates: matrices F_1 to F_7 with Q_s(x) = (1,x) F_s (1,x)', and v; all numbers are doubles and are taken as exact |
| `pq/two/prove2.py`, `pq/two/boxw.py`, `pq/disc100.json` | the proof |
| `boxes/CASE.json` | the boxes of the finished proof |
| `pq/two/complete.py` | the nine cases together: hashes, same v, all pieces present, exact covering, every pattern of rates has a case |
| `pq/two/control.py` | wrong certificates must be rejected |
| `pq/second100.py` | second check, shares no code with the first |
| `pq/e2e100.py`, `pq/pq.py` | comparison with the original model file |
| `logs/` | output of the runs |

## Run

From this folder:

    mkdir -p new
    python pq/two/boxw.py cert/A.npz table                                         # writes pq/disc100.json, seconds
    for c in A B1 B2 B3 B4 B5 B6 B7 B8; do python pq/two/prove2.py cert/$c.npz $c new/$c.json 4; done     # about an hour of one processor
    python pq/two/complete.py cert 100
    python pq/two/control.py cert/A.npz
    python pq/e2e100.py cert PATH/popdynm100.nl 36
    python pq/second100.py cert/B8.npz B8 boxes/B8.json 4 41 7 1500                # every 41st group of boxes from number 7 on, at most 1500 seconds

## What was checked

1. **Proof.** All pieces of all nine cases are proved, on two computers (`logs/prove_*.log`: second computer, from a fresh copy of this folder).
2. **Completeness.** `logs/complete.txt`.
3. **Second check.** All in ball arithmetic, but only on a sample of the boxes (`logs/second_*.log`); no failure. On the first computer another program for this check confirmed all of the 198 boxes it sampled. A full run would take days of processor time.
4. **Original model.** For 36 random choices of the rates, four in each case, the original file is solved for the counts. Its objective equals the bound plus the sum of the eight expressions up to a relative error of about 1e-13, and every expression is positive (`logs/e2e.log`). This is a numerical test of the reduction, not a proof.
5. **Controls.** With v above the best known value, or with one observation changed by 2%, the program rejects the certificate (`logs/control_first_machine.txt`).

## How the certificates were found

By a semidefinite program on a finite set of points, as for `popdynm50`, with the part of Q outside the chosen curve shapes measured in a weaker norm. This part is floating point and does not matter for the proof.
