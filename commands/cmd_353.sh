# recorded: waterno2_24
cd .; .venv/bin/python -W ignore - <<'E' 2>&1 | grep -v ^first | cut -c1-500
from ledger import *; import numpy as np
x=np.load('runs/w2/wn2pt_24.npy')
r=rec('waterno2_24',6680.34,'numeric','tank levels and station flows with stored-energy shift, piecewise planes; MILP bound 6680.6475 lowered by 0.307 for plane shortfalls (largest total found by zooming in on the worst points of every piece, two runs: 0.244, 0.256); not a certificate; independent of the Alviz-Meza preprint, same idea',x=x); print({k:r.get(k) for k in ('new_dual','new_primal','viol','relgap','closed')})
E
for f in labels merge_b mksum report audit; do perl -e 'alarm 58; exec @ARGV' .venv/bin/python -W ignore $f.py 2>&1 | grep -v ^first | tail -2 | cut -c1-220; done; sed -n 5,32p results/SUMMARY.md | cut -c1-210; cat results/COMBINED.md | head -30 | cut -c1-200
