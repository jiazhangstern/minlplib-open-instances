"""acfin.py name UB survivors_file level : finish the search from the COMPLETE list of survivors at a level. Each further level: extend by the next pair of spins, build a certificate for exactly this population, drop what it excludes; at the end evaluate f exactly"""
import sys,time; from aclev import *
nm,UB,fn,m=sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]); s=Inst(nm); N=s.N; O=sorted(range(N),key=lambda i:(abs(i-(N-1)/2),i)); T=UB+.5; t0=time.time(); rng=np.random.default_rng(1)
u=np.fromfile(fn,dtype=np.uint64); S=np.ones((len(u),N),np.int8); 
for i in range(N): S[(u>>np.uint64(i))&np.uint64(1)==1,i]=-1
print(nm,'survivors at level',m,len(S),flush=True); tot=0
def fex(S):
    v=np.full(len(S),s.K,np.int64)
    for t,c in s.f.items():
        p=S[:,t[0]].astype(np.int64)
        for i in t[1:]: p=p*S[:,i]
        v+=c*p
    return v
def run(S,m):
    global tot
    while m<N and len(S):
        r=min(2,N-m)
        for j in range(r): S=np.repeat(S,2,axis=0); S[1::2,O[m+j]]=-1
        m+=r; tot+=len(S)
        if m==N: break
        for it in range(3):
            A=S if len(S)<=6000 else S[rng.choice(len(S),6000,replace=False)]; c=s.solve(O[:m],A)
            if c['er']>1.: print('  level',m,'residual',c['er'],'not used',flush=True); break
            k=ev(c,S)<=T; f0=k.mean(); S=S[k]
            if f0<.3 or len(S)==0: break
        print('  level',m,'left',len(S),'%.0fs'%(time.time()-t0),flush=True)
        if len(S)>20000000: raise SystemExit('too many')
    return S
E_=run(S,m); 
if len(E_):
    v=fex(E_); print('exact values: complete vectors',len(E_),'lowest',v.min(),'number <= UB',(v<=UB).sum()); b=E_[v.argmin()]; print(''.join('+' if x>0 else '-' for x in b)); np.save('runs/acbest_%s.npy'%nm,b)
    print('RESULT',nm,'COMPLETE lowest value',min(v.min(),10**9),'UB',UB,'steps',tot,'%.0fs'%(time.time()-t0))
else: print('RESULT',nm,'COMPLETE nothing <= UB (contradicts the listed point: investigate)')
