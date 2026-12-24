# recorded: blendgap
cd . && pkill -CONT -f "dose_bb 0 0 1"; pkill -f "dose_bb 0 0 1"; .venv/bin/python - <<'EOF'
import sys; sys.path.insert(0,'.'); from ledger import *
b=-19134.69112*(1)-1e-5; print(rec('blendgap',b,'numeric','Structure: two lines empty sources 1,2,3 and 4,5,6 in order and each batch mixes at most one source from each line; batch revenue is batch size times a function of the shares. For each of the 6 possible orders a linear program over source prices bounds revenue, with the price condition checked on 400,000 blends per source pair plus a Lipschitz margin (blend2.py; all 292 model rows used were matched in the source file). Double precision.',primal=-19134.61029,optimal=True))
got={int(l.split()[1]) for l in open('runs/dose4.log') if l.startswith('part')}; m=[4+16*i for i in range(64) if 4+16*i not in got]; print('missing part',m); open('runs/dose4_missing','w').write(' '.join(map(str,m)))
s=open('dose_bs.c').read(); s=s.replace("KK[10]={2,2,0,1,2,2,0,1,0,1},AA[10]={0,1,1,1,0,1,0,0,1,1}","KK[16]={2,2,0,1,2,2,0,1,0,1,2,2,0,1,0,1},AA[16]={0,1,1,1,0,1,0,0,1,1,0,1,0,0,1,1}"); open('dose_bs16.c','w').write(s)
EOF
clang -O3 -march=native -ffp-contract=off -o dose_bs16 dose_bs16.c -lm; M=$(cat runs/dose4_missing); echo "cd $PWD; i=0; while [ \$i -lt 64 ]; do echo \$(($M+1024*i)); i=\$((i+1)); done | xargs -P 6 -I{} sh -c 'NB=16 SPL={} nice -n 2 ./dose_bs16 0 0 1 173.965 3000 | sed \"s/^/part {} /\" >> runs/dose5.log'; echo ALLDONE >> runs/dose5.log" > runs/dose5.sh; rm -f runs/dose5.log; (nohup sh runs/dose5.sh >/dev/null 2>&1 &) ; sleep 25; grep -c PROVED runs/dose5.log; .venv/bin/python - <<'EOF'
import sys; sys.path.insert(0,'.'); 
EOF
uptime
