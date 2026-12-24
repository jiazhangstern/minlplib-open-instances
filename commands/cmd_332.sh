# recorded: acopf_case13659pegase_qcqp
cd .; .venv/bin/python -W ignore - <<'E' | grep -v ^first
import sys; sys.path.insert(0,'.')
from ledger import *
r=rec('acopf_case13659pegase_qcqp',381066.125,'numeric','semidefinite relaxation on overlapping network pieces of at most 40 buses; equality multipliers corrected by weighted least squares, bound re-evaluated from the multipliers'); print(r['new_dual'],r['relgap'],r['how'][:80])
E
sed -n 12,60p crude.py | cut -c1-330; grep -hE "^RESULT|bound" runs/*rude* 2>/dev/null | tail -8 | cut -c1-200; ls runs | grep -i crude; nohup nice -n 5 .venv/bin/python -W ignore crude.py crudeoil_li03 mc 1200 3 > runs/op/li03_mc.log 2>&1 &
sleep 50; tail -5 ./runs/op/li03_mc.log | cut -c1-200
