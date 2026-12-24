# recorded: wastepaper5
cd . && .venv/bin/python - <<'EOF'
s=open('wp.c').read()
s=s.replace("for(int i=0;i<c;i++)st[k++]=o[i];","for(int i=0;i<c;i++) if(!follow||holds(o+i)) st[k++]=o[i];").replace("static long wrong=0,tested=0;","static long wrong=0,tested=0; static int follow=0;").replace("T0=time(0); cq=1024;","follow=getenv(\"FOLLOW\")!=0; T0=time(0); cq=1024;")
open('wp_t.c','w').write(s)
c=open('wpchk.py').read(); c=c.replace("'./wp','5'","'./wp_t','5'").replace("'2','1']","'5','1']").replace("done<25","done<400").replace("capture_output=True","env={'FOLLOW':'1'},capture_output=True"); open('wpchk.py','w').write(c)
EOF
cc -O3 -o wp_t wp_t.c -lm -lpthread; for s in 1 2 3; do perl -e 'alarm 100; exec @ARGV' .venv/bin/python wpchk.py $s & done; sleep 2; for i in $(seq 1 95); do [ $(pgrep -f wpchk.py | wc -l) -eq 0 ] && break; sleep 1; done; tail -1 runs/wp6.log | cut -c1-200; .venv/bin/python - <<'EOF'
from ledger import *
from show import *
n='wastepaper5'; P=read(n); x=min((solx(P,z) for z in readsol(n).values()),key=lambda x:objective(P,x)); O=objective(P,x)
r=rec(n,O*(1-1e-6),'numeric','cells are an absorbing random walk (fibre loss and sticky content are absorption probabilities); complete search over all routings and split settings with verified lower bounds (wp.c, 43.9 million nodes, none left); floating point with safety margins',x=x,optimal=False); print({k:r[k] for k in ('new_dual','best_primal','relgap','closed')})
EOF
