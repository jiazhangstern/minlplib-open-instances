# faclay60, faclay70, faclay75, faclay80

Single-row layout. The lower bound comes from a semidefinite relaxation: one +1/-1 variable for each pair ("i before j"), the 3-cycle equations, triangle inequalities and Lovász-Schrijver type cuts. The certificate is a set of multipliers. The checker forms the dual matrix again and shows that it is positive semidefinite.

| instance | certificate | cuts | proved lower bound | best order | relative gap |
|---|---|---|---|---|---|
| faclay60 | `certificates/faclay60_cert.npz` | 484,910 | 1477705.6742 | 1477834 | 8.684e-05 |
| faclay70 | `certificates/faclay70_cert.npz` | 325,164 | 1528401.3036 | 1528537 | 8.878e-05 |
| faclay75 | `certificates/faclay75_cert.npz` | 411,534 | 2393230.2040 | 2393456 | 9.435e-05 |
| faclay80 | `certificates/faclay80_cert.npz` | 982,925 | 2068892.6593 | 2069097.5 | 9.901e-05 |

"Closed" means a relative gap below 1e-4. The best orders are not proved to be exactly optimal.

## Check

Run from this folder:

    sh run_checks.sh python3
    python work/sdpver2.py 80 certificates/faclay80_cert.npz      # one instance

Expected: "all valid", "Cholesky succeeded" and the bounds in the table. The four checks run together and take 1 to 2 minutes and a few GB of memory. The logs of the run on these files are `checks/check_faclay60.log`, `70`, `75`, `80` and `checks/check_points.log`. The checker needs only numpy, and pandas for the model reader.

What the checker does:

1. reads the data in `runs/faclayNN.dat` and compares them with the model file;
2. checks that every cut has one of the two valid forms;
3. rounds the multipliers to multiples of 2^-20, so that the dual matrix is formed without rounding error;
4. runs a Cholesky factorisation of the matrix minus a safety shift that is larger than the rounding error of the factorisation (Rump 2006);
5. adds up the bound in rational arithmetic;
6. tests the whole identity on the best order and on 6 random orders.

## How the certificates were made

The scripts use random numbers only in the search for good orders (`fls.py`, seed 1), not in the bound.

| instance | steps |
|---|---|
| all | `python work/fls.py N SECONDS 1` (order), `python work/wr_fac.py N work/fac_N_1.npy` (model point) |
| faclay60 | `python work/sdpf.py 60 75`, then `sdpf.py 60 1300 r`, then `sdpf.py 60 5400 r`. Logs `runs/sdp60.log`, `sdp60b.log`, `sdp60c.log`. The last run was stopped by hand once the certificate was good enough. |
| faclay70 | `sdpf.py 70 1500`, `sdpf.py 70 5400 r`, `sdpf2.py 70 10800 resume`, `sdpf3.py 70 10800 resume`, then `comb.py 70 50` (best combination of the stored multipliers). Logs `runs/sdp70*.log`. |
| faclay75 | `sdpf.py 75 6000`, `sdpf2.py`, `sdpf3.py`, `sdpf4.py` with `resume`, `comb.py`, then `sbm.py 75 85` and `sbm.py 75 45` (spectral bundle). Logs `runs/sdp75*.log`, `runs/combl75.log`. |
| faclay80 | `sdpf.py 80 9000`, `sdpf2.py`, `sdpf3.py`, `sdpf4.py` with `resume`, `comb.py`, `sbm.py`, `sbm2.py`, `sbm3.py 80 2400 25 32 1` with the environment variable `U0=15`. Logs `runs/sdp80*.log`, `runs/sdpf4_80b.log`, `runs/sbm80*.log`. |

Making them again takes hours and need not give the same multipliers, because the runs were stopped and restarted by hand and the scripts changed in between. The proof does not depend on this: the check uses only the certificate and the model.

## Not here

- The restart files of the first-order method, which the check does not need. Over 100 MB: `sdp_80.npz` (138.6 MB), `sdp_75.npz` (111.9 MB), `sdp_80_bak2.npz` (107.7 MB), `sdp_80_bak.npz` (103.8 MB). Smaller: `sdp_70.npz` (92.2 MB), `sdp_60.npz` (64.1 MB) and backups. They are still on the local disk.
- Logs of the last short `comb.py` and `sbm.py` runs for 70 and 75. They were printed on the screen and not saved.

## Changes for this folder, and assumptions

- In `sdpver2.py` the last line, which wrote a second copy of the certificate, was removed, and the default path points to `certificates/`.
- The positive semidefinite step relies on IEEE double arithmetic and on the rounding error bound for the Cholesky factorisation.
- The library's own points are in `data/`; the improved orders are in `results/sol/`.

## Versions

Python 3.12.14, numpy 2.5.5, scipy 1.18.1, pyscipopt 6.3.0 (SCIP 10.0.2, SoPlex 8.0.2), highspy 1.16.1, clarabel 0.11.1, numba 0.68.1, casadi 3.8.2, mpmath 1.4.1, networkx 3.7, pandas 3.1.2; Apple clang 21.0.0; macOS 26 on an Apple M5 Pro (18 cores). Only open-source solvers.
