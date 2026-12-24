"""acauto.py name UB startlevel threads [finish]: continue from the certificates up to startlevel in runs/accerts_<name>.txt; each round: complete C search down to the last level, survivors -> certificate for the next level, built on the real survivors"""
import sys,time,subprocess,re,os; from aclev import *
nm,UB,m,th=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]; FIN=int(sys.argv[5]) if len(sys.argv)>5 else 200000; s=Inst(nm); N=s.N; O=sorted(range(N),key=lambda i:(abs(i-(N-1)/2),i)); T=UB+.5; t0=time.time(); rng=np.random.default_rng(3); tag=nm.replace('autocorr_bern','')
L=open('runs/accerts_%s.txt'%nm).read().split('\n'); a=L[0].split(); nT,nL=int(a[2]),int(a[3]); p=2+nT; blocks=[]
for l in range(nL):
    n=int(L[p].split()[2]); 
    if int(L[p].split()[0])<=m: blocks.append('\n'.join(L[p:p+1+n]))
    p+=n+1
assert int(blocks[-1].split()[0])==m; F='runs/accerts2_%s.txt'%nm; B='runs/acsurv2_%s.bin'%tag
def write(): open(F,'w').write('%d %d %d %d\n'%(N,UB,nT,len(blocks))+'\n'.join(L[1:2+nT])+'\n'+'\n'.join(blocks)+'\n')
def spins(u):
    S=np.ones((len(u),N),np.int8)
    for i in range(N): S[(u>>np.uint64(i))&np.uint64(1)==1,i]=-1
    return S
c=None; share=1.
while True:
    sk=1 if c is None and len(sys.argv)<7 else max(1,int((int(sys.argv[6]) if c is None else c*4*share)/3e6)); c0=c
    if sk>1 and c0 is not None and c*4*share<2*FIN: sk=1
    write(); out=subprocess.run(['./acsearch2',F,th,str(m),B,str(sk)],capture_output=True,text=True).stdout; print('\n'.join(out.strip().split('\n')[-2:]),'| %.0fs'%(time.time()-t0),flush=True); c=int(re.search(r'survivors (\d+)',out)[1]); w=int(re.search(r'written (\d+)',out)[1]); assert w*8==os.path.getsize(B)
    if (c<=FIN or m>=N-6) and w==c: break
    if c<=FIN or m>=N-6: raise SystemExit('sampled list at the last level: rerun')
    u=np.memmap(B,dtype=np.uint64,mode='r'); q=np.sort(rng.choice(w,min(w,8000),replace=False)); S=spins(np.array(u[q])); del u
    for j in range(2): S=np.repeat(S,2,axis=0); S[1::2,O[m+j]]=-1
    m+=2; best=None; A=S if len(S)<=6000 else S[rng.choice(len(S),6000,replace=False)]
    for it in range(3):
        x=s.solve(O[:m],A)
        if x['er']>1.: print('  residual',x['er'],flush=True); break
        k=ev(x,S)<=T
        if best is None or k.sum()<best[1]: best=(x,k.sum())
        if k.sum()<1500: break
        A=S[k]; A=A if len(A)<=6000 else A[rng.choice(len(A),6000,replace=False)]
    if best is None: raise SystemExit('no usable certificate at level %d'%m)
    share=best[1]/len(S); x=best[0]; q=[(t,v) for t,v in x['q'].items() if v]; blocks.append('\n'.join(['%d %.17g %d'%(m,x['g'],len(q))]+['%d %.17g %s'%(len(t),v,' '.join(map(str,t))) for t,v in q])); print('level',m,'predicted share kept %.4f'%(best[1]/len(S)),'%.0fs'%(time.time()-t0),flush=True)
print('SWITCH to list finish: level',m,'survivors',c,flush=True)
subprocess.run([sys.executable,'acfin.py',nm,str(UB),B,str(m)])
