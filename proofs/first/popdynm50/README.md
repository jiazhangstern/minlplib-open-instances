# popdynm50

| | |
|---|---|
| lower bound | 19744.5853 |
| best known point (from the library) | 19746.5451562798, violation 9.1e-11 |
| relative gap | 9.93e-5 |
| evidence | validated: ball arithmetic and proved rounding bounds |

The library lists the lower bound 0.

## The model

Eight life stages of a marine population form a chain. The unknowns are 15 rates: growth g1 to g7 and mortality m1 to m8, all nonnegative and without upper limits. Stage s loses c_s (g_s + m_s) and receives g_(s-1) c_(s-1) from the stage before. The differential equations are discretised with 50 elements and two collocation points per element. The objective is the squared distance to 21 observations of each stage. The initial counts are free.

## The proof

Let k = g + m be the exit rate of a stage and x = k c its outflow, given by its values at the 100 collocation points. Stage s+1 receives theta x with theta = g/k between 0 and 1. If k = 0, then x = 0 and any theta will do.

For fixed k and theta, the outflow and the 21 counts of a stage depend linearly on (1, x_in, c0), where c0 is the initial count of the stage. The certificate contains quadratic functions Q_1, ..., Q_7 of the outflow and a number v, such that for every stage s

    |counts - observations|^2 + Q_s(x_out) - Q_(s-1)(x_in) >= 0        for all x_in, all c0, all k in [0, infinity), all theta in [0, 1]

with Q_0 = v and Q_8 = 0. In the sum over all stages the functions Q cancel, so the sum of squares is at least v at every feasible point. In the units of the model this is the bound 1e5 v = 19744.5854.

Each inequality says that a matrix of order 102 (order 2 for the first stage), which depends on two numbers, is positive semidefinite. With tau = k h / (1 + k h), where h is the length of an element, the two numbers (tau, theta) run over the unit square. So the proof consists of eight statements over a square.

## Files

| file | purpose |
|---|---|
| `pq/p50f.npz` | the certificate: Q_1 to Q_7 on 49 curve shapes, plus a multiple of the squared norm, and v; all numbers are doubles and are taken as exact |
| `pq/prove.py`, `pq/boxv.py`, `pq/disc50.json` | the proof: covers the square by boxes and shows for each box that the matrix is positive definite |
| `pq/p50f_boxes.json` | the 3743 boxes |
| `pq/second.py` | second check, shares no code with the first |
| `pq/e2e.py`, `pq/pq.py` | comparison with the original model file |
| `logs/` | output of the runs |

## Run

From this folder:

    python pq/boxv.py pq/p50f.npz table                       # writes pq/disc50.json, seconds
    python pq/prove.py pq/p50f.npz 8 boxes.json               # 8 processes, about 20 seconds
    python pq/second.py pq/p50f.npz pq/p50f_boxes.json 8      # about 30 minutes
    python pq/e2e.py pq/p50f.npz PATH/popdynm50.nl

`second.py` accepts a further number n and then checks only every n-th group of boxes.

## What was checked

1. **First proof.** The entries of the matrices are power series in tau. Their coefficients are computed in ball arithmetic, and the rest is bounded with Cauchy's estimate on a circle without poles. Matrix products use doubles with proved rounding bounds. On each box the matrix polynomial is written in Bernstein form, and every control matrix, minus all error bounds, must have a Cholesky factor.
2. **Second check.** It takes the coefficients from the model file and does everything in ball arithmetic, without rounding bounds made by hand. The remainder comes from Taylor's formula with an enclosed derivative. It also shows with exact fractions that the boxes cover the square. Where a box does not pass at once, it is cut into smaller ones (41 boxes at most needed this; 3784 pieces in all).
3. **Rounded coefficients.** The model file rounds the collocation points to 14 digits and some observation weights to 15. Both programs enclose the rounded values.
4. **Original model.** For five random choices of the rates, the original file is solved for the counts. Its objective equals the bound plus the sum of the eight expressions, up to a relative error of 2e-15. This is a numerical test of the reduction, not a proof; the algebra is given above.
5. **Controls.** With v raised above the best known value, both programs reject the certificate, as they must. With one observation changed by 2%, the first program rejects it too. (The second program reads the observations from `runs/popdynm50_data.txt`, which agrees with the model file in all 168 values.)

## How the certificate was found

`programs/pq/`: a semidefinite program for the Q_s on a finite set of points (tau, theta), solved by an own interior-point method (`pd.py`), then points and curve shapes were added where an inequality failed (`cover.py`, `cover2.py`). This part is floating point and does not matter for the proof.
