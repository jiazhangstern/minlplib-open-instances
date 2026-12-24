# recorded: dosemin2d
cd . && cat runs/dose_final_001_173.979.log >> runs/dose_final.log; perl -e 'alarm 40; exec @ARGV' .venv/bin/python - <<'EOF'
import sys,re; sys.path.insert(0,'.'); from ledger import *
L=[l for l in open('runs/dose_final.log') if ' PROVED ' in l]; ok={re.search(r'widths (\d+)',l).group(1):float(re.search(r'target ([\d.]+)',l).group(1)) for l in L}; print(len(ok),min(ok.values())); assert len(ok)==20 and min(ok.values())==173.979
r=rec('dosemin2d',173.979,'numeric','All 20 choices of the three helmet widths searched separately: 6-D branch and bound over the shot positions, intensities eliminated by LP duality, bound re-evaluated from the multipliers with Taylor remainders; multipliers from a small LP that includes the movement of the shots (dose_mv.c, 616,027 boxes for the hardest choice, none left). Checked on 360 true plans (dosechk_mv.py) and with a target above the optimum, which is not proved. Double precision.',primal=173.98058251872); print(r['relgap'],r['closed'])
import json; lv=json.load(open('live_bounds.json')).get('dosemin3d',{}); print('dosemin3d live',lv.get('primals',[])[:3],[(d['bound'],d['solver']) for d in lv.get('duals',[])])
EOF
F=$(find data -name "dosemin3d.gms" | head -1); echo $F; wc -c $F; head -c 1500 $F; echo; grep -n "^ *Positive\|^ *Binary\|^ *Integer\|x[0-9]*\.up\|x[0-9]*\.lo" $F | head -5 | cut -c1-400; tail -c 700 $F
