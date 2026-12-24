# recorded: autocorr_bern50-50
cd .; export VECLIB_MAXIMUM_THREADS=1 RAYON_NUM_THREADS=1; .venv/bin/python -W ignore acrec.py runs/ac5_70k_6.log 2>&1 | tail -1
.venv/bin/python -W ignore - <<'E' 2>&1 | tail -2
from ledger import rec
r=rec('autocorr_bern50-50',-168296.0,'numeric-cert','complete search over all spin vectors up to the three symmetries (sign, alternating sign, mirror), pruned by level certificates: sum-of-squares lower bounds with prefix-dependent offset, residuals charged; final vectors evaluated in integers; lowest value = listed optimum (acgen.py, acsearch2.c, acfin.py); method reproduces 40-40',optimal=True); print(r['name'],r['new_dual'],r['best_primal'],r['relgap'],r.get('closed'))
E
./acsearch2 runs/accerts_autocorr_bern55-55.txt 5 33 runs/acsurv_55-55.bin; .venv/bin/python accheck.py autocorr_bern55-55 & (.venv/bin/python acgen.py autocorr_bern45-45 -112916 4000 21,23,25,27,29 > runs/acgen_45-45.log; tail -2 runs/acgen_45-45.log; ./acsearch2 runs/accerts_autocorr_bern45-45.txt 2 29 runs/acsurv_45-45.bin | tail -1; .venv/bin/python acfin.py autocorr_bern45-45 -112916 runs/acsurv_45-45.bin 29 | tail -3) & wait
