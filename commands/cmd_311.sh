# recorded: autocorr_bern60-60
cd .; .venv/bin/python -W ignore - <<'E' 2>&1 | tail -1
from ledger import rec
r=rec('autocorr_bern60-60',-350928.0,'numeric-cert','complete search over all spin vectors up to the three symmetries (sign, alternating sign, mirror), pruned by level certificates: sum-of-squares lower bounds with prefix-dependent offset, residuals charged; final vectors evaluated in integers; lowest value = listed optimum (acauto.py, acsearch2.c, acfin.py); method reproduces 40-40 and 45-45',optimal=True); print(r['name'],r['new_dual'],r['best_primal'],r['relgap'],r.get('closed'))
E
pgrep -f "acauto.py autocorr_bern60-45" | xargs kill; pkill -f "acsearch2 runs/accerts2_autocorr_bern60-45"; sleep 1; cp runs/acsurv2_60-45.bin runs/acsurv36_60-45.bin; ls -la runs/acsurv*60-45* | awk '{print $5,$9}'; tail -4 runs/acauto_60-45.log
sed 's#runs/accerts_%s.txt#%s#; s#%nm).read().split(chr(10))#X#' accheck.py > /dev/null; .venv/bin/python - <<'E'
s=open('./accheck.py').read(); s=s.replace("open('runs/accerts_%s.txt'%nm)","open(sys.argv[2] if len(sys.argv)>2 else 'runs/accerts_%s.txt'%nm)"); open('./accheck.py','w').write(s)
E
.venv/bin/python accheck.py autocorr_bern60-60 runs/accerts2_autocorr_bern60-60.txt | tail -6
cat > acgen2.py <<'E'
"""acgen2.py name UB certfile level samplefile total maxlevel out : deeper certificates from a uniform sample of the true survivors (no full search in between), with estimates of the survivor counts"""
import sys,time; from aclev import *
nm,UB,cf,m,bf,tot,ML,out=sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5],float(sys.argv[6]),int(sys.argv[7]),sys.argv[8]; s=Inst(nm); N=s.N; O=sorted(range(N),key=lambda i:(abs(i-(N-1)/2),i)); T=UB+.5; rng=np.random.default_rng(3); t0=time.time(); PO=300000
L=open(cf).read().split('\n'); a=L[0].split(); nT,nL=int(a[2]),int(a[3]); p=2+nT; blocks=[]
for l in range(nL):
    n=int(L[p].split()[2]); lev=int(L[p].split()[0])
    if lev<=m: blocks.append('\n'.join(L[p:p+1+n]))
    p+=n+1
def write(): open(out,'w').write('%d %d %d %d\n'%(N,UB,nT,len(blocks))+'\n'.join(L[1:2+nT])+'\n'+'\n'.join(blocks)+'\n')
u=np.memmap(bf,dtype=np.uint64,mode='r'); q=np.sort(rng.choice(len(u),min(PO,len(u)),replace=False)); u=np.array(u[q]); S=np.ones((len(u),N),np.int8)
for i in range(N): S[(u>>np.uint64(i))&np.uint64(1)==1,i]=-1
print(nm,'start level',m,'survivors %.3e'%tot,'sample',len(S),flush=True)
while m<ML and len(S)>200:
    for j in range(2): S=np.repeat(S,2,axis=0); S[1::2,O[m+j]]=-1
    m+=2; tot*=4
    if len(S)>PO: k=rng.choice(len(S),PO,replace=False); S=S[k]
    A=S if len(S)<=6000 else S[rng.choice(len(S),6000,replace=False)]; best=None
    for it in range(3):
        x=s.solve(O[:m],A)
        if x['er']>1.: print('  residual',x['er']); break
        k=ev(x,S)<=T
        if best is None or k.sum()<best[1].sum(): best=(x,k)
        if k.sum()<1500: break
        A=S[k]; A=A if len(A)<=6000 else A[rng.choice(len(A),6000,replace=False)]
    if best is None: break
    x,k=best; tot*=k.mean(); S=S[k]; q=[(t,v) for t,v in x['q'].items() if v]; blocks.append('\n'.join(['%d %.17g %d'%(m,x['g'],len(q))]+['%d %.17g %s'%(len(t),v,' '.join(map(str,t))) for t,v in q])); write(); print('level',m,'share kept %.4f'%k.mean(),'survivors %.3e'%tot,'sample',len(S),'%.0fs'%(time.time()-t0),flush=True)
E
grep -c . runs/accerts2_autocorr_bern60-45.txt; VECLIB_MAXIMUM_THREADS=2 RAYON_NUM_THREADS=2 nohup .venv/bin/python acgen2.py autocorr_bern60-45 -480656 runs/accerts2_autocorr_bern60-45.txt 36 runs/acsurv36_60-45.bin 4742436962 56 runs/accerts3_autocorr_bern60-45.txt > runs/acgen2_60-45.log 2>&1 &
