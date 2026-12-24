# recorded: maxcsp-langford-3-11
cd . && cat > lftest.py <<'EOF'
import random,subprocess,itertools; random.seed(3); bad=0
for t in range(120):
    ng=random.randint(3,5); G=[];n=0
    for g in range(ng): k=random.randint(2,5); G.append(list(range(n,n+k))); n+=k
    gp={v:g for g,L in enumerate(G) for v in L}; E=[(a,b) for a in range(n) for b in range(a+1,n) if gp[a]!=gp[b] and random.random()<.62]; S=set(E)
    open('runs/lt.txt','w').write('%d %d %d\n'%(ng,n,len(E))+'\n'.join(' '.join(map(str,[len(g)]+g)) for g in G)+'\n'+'\n'.join('%d %d'%e for e in E)+'\n')
    opt=min(sum((a,b) in S for a,b in itertools.combinations(c,2)) for c in itertools.product(*G))
    for B in (0,1,2,3):
        o=subprocess.run(['./langford','runs/lt.txt',str(B)],capture_output=True,text=True).stdout; r=int(o.split()[2]) if o.startswith('found') else None; bad+=(r!=(opt if opt<=B else None))
print('langford search vs brute force: mismatches',bad,'of 480')
EOF
.venv/bin/python lftest.py && .venv/bin/python - <<'EOF'
from ledger import rec; r=rec('maxcsp-langford-3-11',2.,'exact','exhaustive branch and prune: no assignment with at most 1 conflict (233,323,348 nodes)',optimal=True); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','closed')})
EOF
.venv/bin/python c16_rec.py chimera_selby-c16-02 2>&1 | cut -c1-200; perl -e 'alarm 80; exec @ARGV' .venv/bin/python c16_verify.py chimera_selby-c16-02 2>&1 | cut -c1-230; cat runs/srdp33.log 2>/dev/null
