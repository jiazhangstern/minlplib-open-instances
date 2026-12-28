# Nuclear reload family: storage-function certificates

**Result.** k_T <= 1.142600001 for `nuclear14`, `nuclear14a` and `nuclear14b`, k_T <= 1.138 for `nuclear25`, `nuclear25a` and `nuclear25b`, and k_T <= 1.158800001 for `nuclear49`, `nuclear49a` and `nuclear49b`. The minima are therefore at least -1.142600001, -1.138 and -1.158800001. The instances stay open: the best points are 1.1297097, 1.1207143 and 1.1515034. "Rigorous" below means: every inequality is checked by `verify.py` in exact rational, interval or ball arithmetic, with the model data read from the .nl file. 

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

5. *Bands.* If the proved value C0 - m(...) + excess is smaller than KLO, no loading has k_T >= KLO. A certificate may also cover only a band KLO <= k_T <= KTOP: its slices then need to hold only k_t <= KTOP + (T-t) a f rho (from 1), and `verify.py` prints `k_T <= KLO or k_T > KTOP`. Bands that lie on top of each other add up: `nuclear25` gets from 1.140 (all k_T) to 1.138 (band 1.138 to 1.1402), `nuclear49` from 1.159917718 (all k_T) to 1.159571481 (band 1.158 to 1.160) and to 1.158800001 (band 1.1588 to 1.1596).

## Programs
- `verify.py CERT.pkl TOL THREADS NAME [NAME...]`: the rigorous check; it prints `PROVED`. Needs python-flint, networkx, mpmath and the compiled `chk`.
- `own_nu.py CERT.pkl NAME BOUND`: test written separately from `verify.py` (own splines and power steps): follows 1,500 random loadings through the certificate and compares every node value, every step sum and the final sum with the verified bounds. Run it after `verify.py`. A test, not a proof.
- `chain.py OUTPUT...`: reads the `PROVED` lines of `verify.py`, puts the bands together and reports any gap between them.
- `control.py CERT.pkl BEST NAME`: damaged certificates that would claim less than the best known point; none may be proved.
- The search program that found the certificates is not included. It is numeric, and the proof does not depend on it.
- `deps/`: the model reader and the program that reads the core data from the .nl files.

## Commands
Run `get_data.py` in the main folder first. Then, in this folder:
```
g++ -O2 -frounding-math -march=native -o chk chk.cpp -lpthread
xz -dk cert/*.xz
python verify.py cert/nuclear14_seed0.pkl 2e-4 2 nuclear14 nuclear14a nuclear14b
python verify.py cert/nuclear25_k1.140.pkl 2e-5 2 nuclear25 nuclear25a nuclear25b > a.txt     # k_T <= 1.140
python verify.py cert/nuclear25_k1.138.pkl 2e-5 2 nuclear25 nuclear25a nuclear25b > b.txt     # k_T <= 1.138 or k_T > 1.1402
python chain.py a.txt b.txt
python verify.py cert/nuclear49_seed0.pkl 1e-5 2 nuclear49 nuclear49a nuclear49b > c.txt      # k_T <= 1.159917718
python verify.py cert/nuclear49_k1.1596.pkl 1e-6 2 nuclear49 nuclear49a nuclear49b > d.txt    # k_T <= 1.159571481 or k_T > 1.1600
python verify.py cert/nuclear49_k1.1588.pkl 1e-5 2 nuclear49 nuclear49a nuclear49b > e.txt    # k_T <= 1.158800001 or k_T > 1.1596
python chain.py c.txt d.txt e.txt
python own_nu.py cert/nuclear14_seed0.pkl nuclear14a 1.142600001
python control.py cert/nuclear49_k1.1588.pkl 1.1515034 nuclear49a
```
Each check takes less than a minute. `verify.out` holds the runs for the first certificates, `verify_nuclear25.out` and `verify_nuclear49.out` those for the newer ones (Linux, x86), `verify_nuclear49_second_computer.out` the check, test and controls for nuclear49 on a Mac (ARM); the nuclear25 certificates were confirmed there as well. `cert/nuclear25_seed0` is the earlier certificate (1.145985987). The number after the certificate is the tolerance of the interval branch and bound; for the band 1.158 to 1.160 it must be 1e-6, because 1e-5 gives 1.159602, just above the next band.
