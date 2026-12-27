# Nuclear reload family: storage-function certificates

**Result.** k_T <= 1.142600001 for `nuclear14`, `nuclear14a` and `nuclear14b`, k_T <= 1.145985986 for `nuclear25`, `nuclear25a` and `nuclear25b`, and k_T <= 1.159890797 for `nuclear49`, `nuclear49a` and `nuclear49b`. The minima are therefore at least -1.142600001, -1.145985987 and -1.159890798. The instances stay open: the best points are 1.1297097, 1.1207143 and 1.1515034. "Rigorous" below means: every inequality is checked by `verify.py` in exact rational, interval or ball arithmetic, with the model data read from the .nl file. 

## Statement
Core with n nodes, steps t = 1..T, m fresh nodes per cycle, K = 1.2 - d, power p_t >= 0 with sum 1 and p <= f, k_t p_t = K_t o (G p_t), K_{t+1} = K_t - a p_t. A certificate proves
**k_T <= max(KLO, C0 - m (psi(D0) - psi(0)) + excess)**, D0 = a (T-1)/m, for every feasible loading. The objective of the models is -k_T, so the dual bound is minus this number.

## Proof
1. *Falls of k.* K_t > 0 falls strictly where p_t > 0, so the Perron root k_t does not increase; p_t is a positive test vector for K_{t+1} o G, so k_{t+1} >= k_t - a f rho, rho = max(1, largest row sum of G) (Collatz-Wielandt). Also k_t <= 1.2 rho.
2. *Slices.* The range of k_t from KLO up is cut into slices, separately per step. An edge (t, q, q2) joins two slices if some fall allowed by 1 connects them. `verify.py` asserts that no edge is missing.
3. *Storage.* Each vertex (t, q) carries functions S_{t,q,i}(d), one per node (cubic splines on 0 <= d <= 1.2), with S_0 = S_T = psi, one convex function. For every edge and w = (1, P, 10(Phi - P), h), P = n p, Phi = n G p, h in [-1, 1] the position of k in the slice:
   - node inequality, 3 variables (d, P, k): S_{t+1,q2,i}(d + a P/n) - S_{t,q,i}(d) + [t = T-1] k/n <= w'Q_{e,i} w. Checked by interval branch and bound (`chk.cpp`); what is left over is the "excess".
   - matrix inequality of dimension n+1: sum_i w'Q_{e,i} w <= C_e when sum P = n, Phi = G P, |h| <= 1 (C_e = C0 in the first step, 0 later). Checked by an LDL' factorisation in ball arithmetic.
   Adding the steps gives k_T + sum_i psi(d_T,i) - psi(d_1,i) <= C0 + excess, where d_1 and d_T are the states at the start and at the end of the cycle.
4. *Reuse.* Every element that is not fresh starts with d_1 >= its predecessor's d_T (equality except in the b versions). psi is convex, and the increments along a chain are nonnegative, so moving the later parts of a chain down to close the gaps only lowers sum psi(d_T) - psi(d_1). Telescoping along the m chains leaves m values psi(chain end) - psi(0), and the chain ends add up to a (T-1) because sum p_t = 1. Jensen: sum psi(d_T) - psi(d_1) >= m (psi(D0) - psi(0)). There are no closed cycles of elements, because K falls strictly along each one and stays positive (`facts` in `handover/work/nbcert.py` asserts what is needed).

## Programs
- `verify.py CERT.pkl TOL THREADS NAME [NAME...]`: the rigorous check; it prints `PROVED`. Needs python-flint, networkx, mpmath and the compiled `chk`.
- `own_nu.py CERT.pkl NAME BOUND`: test written separately from `verify.py` (own splines and power steps): follows 1,500 random loadings through the certificate and compares every node value, every step sum and the final sum with the verified bounds. Run it after `verify.py`. A test, not a proof.
- `control.py CERT.pkl BEST NAME`: damaged certificates that would claim less than the best known point; none may be proved.
- The search program that found the certificates is not included. It is numeric, and the proof does not depend on it.
- `deps/`: the model reader and the program that reads the core data from the .nl files.

## Commands
Run `get_data.py` in the main folder first. Then, in this folder:
```
g++ -O2 -frounding-math -march=native -o chk chk.cpp -lpthread
xz -dk cert/*.xz
python verify.py cert/nuclear14_seed0.pkl 2e-4 2 nuclear14 nuclear14a nuclear14b
python verify.py cert/nuclear25_seed0.pkl 2e-6 2 nuclear25 nuclear25a nuclear25b
python verify.py cert/nuclear49_seed0.pkl 2e-6 2 nuclear49 nuclear49a nuclear49b
python own_nu.py cert/nuclear14_seed0.pkl nuclear14a 1.142600001
python own_nu.py cert/nuclear25_seed0.pkl nuclear25a 1.145985986
python own_nu.py cert/nuclear49_seed0.pkl nuclear49a 1.159890797
```
Each check takes under 20 seconds, each test about a minute. `verify.out` holds the first runs (Linux, x86) and, at the end, the runs on a Mac (ARM) with the bounds stated above. The second number is the tolerance of the interval branch and bound; with 2e-4 the bounds are slightly weaker (1.146289770 for the nuclear25 family).
