# topopt-mbb_60x40_50 and topopt-cantilever_60x40_50: lower bounds (class: floating point)

| instance | lower bound | library | best point | gap |
|---|---|---|---|---|
| topopt-mbb_60x40_50 | 10.561257 | 10.19900461 | 11.23639465 | 6.0% |
| topopt-cantilever_60x40_50 | 9.127777 | 8.88779974 | 9.98281026 | 8.6% |

**Not closed.**

## Argument (translation bound on the finite mesh)
Compliance = sum_e f_e K^+ f_e, where f_e are the 5 stress amplitudes of element e (0 if e is empty) and G f = F is the equilibrium at the nodes. The usual relaxation divides by x_e, which makes grey areas too stiff.

1. Take a quadratic form M on patches of 2x2 elements (one patch per node) such that Q(d) = sum_P d_P M d_P <= 0 for every field d in equilibrium without load (G d = 0). This is the discrete version of the null Lagrangian det(stress) of homogenisation theory.
2. For a reference field f* with G f* = F: compliance = sum_P f_P (K^+/4 + M) f_P - Q(f) >= sum_P [f_P (K^+/4 + M) f_P - 2 f*_P M f_P] + Q(f*), because Q(f - f*) <= 0.
3. The right side is a sum over patches. With multipliers for equilibrium, volume and the four copies of every element it splits into one minimum per patch over the allowed 0/1 patterns. The checkerboard rows of the model forbid the two diagonal patterns. This is essential: with them there is no gain.
4. MBB beam: the left edge is a line of symmetry, and patches there are completed by mirror images. The roller at the corner only carries the load.
5. Cantilever: the left edge is clamped, so the difference of two solutions may have any reaction there. The form is therefore weighted by node column (0 at the wall, 1 from column 8 on), and a damping term is taken off in the first seven element columns.

## Commands
Python with numpy, scipy and pandas; `get_data.py` in the main folder fetches the models.

    python mesh.py topopt-mbb_60x40_50                           # compares all element matrices and rows with the mesh, writes the .npz file
    python tverify.py topopt-mbb_60x40_50 cert_mbb.npz           # the bound, seconds to a minute
    python neg.py topopt-mbb_60x40_50 cert_mbb.npz               # altered certificates
    python own.py topopt-mbb_60x40_50 cert_mbb.npz               # further tests, see below

The same with `topopt-cantilever_60x40_50` and `cert_can.npz`.

The certificates were found with `sdpM.py`, `opt.py`, `opt2.py`, `wall.py` and `mkcert.py`. These programs are stored as they were used; they need intermediate files that are not included.

## Checks
- `tverify.py` proves the sign of the form on the whole mesh by a banded Cholesky factorisation with a margin of 1e-6, and that every pattern matrix is positive definite.
- `own.py`: the largest eigenvalue of the form is negative; the bound computed in another way agrees to 1e-8; the identity behind step 2 holds for 20 random fields to a relative 3e-15. Both bounds were repeated on a second computer with the mesh rebuilt from the original models.
- For real designs the Lagrangian value lies between the bound and the compliance.
- A form that is not negative on equilibrium fields is rejected; disturbed certificates give smaller bounds (`logs/`).
