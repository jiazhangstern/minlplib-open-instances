# recorded: chp_shorttermplan1b
cd . && perl -e 'alarm 50; exec @ARGV' .venv/bin/python - <<'EOF'
import sys; sys.path.insert(0,'.'); from ledger import *
r=rec('chp_shorttermplan1b',254.1187211,'solver','Fuel curves q(load)*on replaced by their exact convex envelopes over the on/off load ranges (perspective tangents for concave curves, chords for convex ones), big-M copies relaxed; five rounds of mixed-integer solves with new tangents (chp.py). Cut formulas checked on 307,200 true points (chpchk.py). The bound is the HiGHS mixed-integer bound, so it rests on that solver and its tolerances.',primal=254.13698423074175); print(r['relgap'],r['closed'])
EOF
date +%H:%M; for f in runs/wbs_*.log; do echo "$f $(grep -E 's\|' $f | tail -1 | cut -c1-150)"; grep -E "RESULT" $f; done; for f in runs/by20_3.log runs/by30_1.log runs/cut_pooling_digabel19_1.log runs/cut_pooling_digabel19_2.log; do echo "$f $(grep -E 's\|' $f | tail -1 | cut -c1-150)"; grep RESULT $f; done; tail -1 runs/cesam3.log | cut -c1-150; tail -1 runs/mcbb_40.log; pgrep -fl "chp.py" | cut -c1-80
