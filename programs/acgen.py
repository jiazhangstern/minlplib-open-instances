"""acgen.py name UB sample level1,level2,... : level certificates for acsearch (each valid for all spin vectors; only their quality depends on the samples)"""
import sys,time; from aclev import *
nm,UB,pop=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); L=[int(x) for x in sys.argv[4].split(',')]; s=Inst(nm); N=s.N; O=sorted(range(N),key=lambda i:(abs(i-(N-1)/2),i)); T=UB+.5; rng=np.random.default_rng(0); S=np.ones((1,N),np.int8); w=1.; tot=0.; t0=time.time(); out=[]; print(nm,'searching for values <=',UB,flush=True)
def dump():
    with open('runs/accerts_%s.txt'%nm,'w') as h:
        h.write('%d %d %d %d\n'%(N,UB,len(s.f)+1,len(out))+' '.join(map(str,O))+'\n0 %d\n'%s.K+''.join('%d %d %s\n'%(len(t),c,' '.join(map(str,t))) for t,c in s.f.items()))
        for m,c in out: q=[(t,v) for t,v in c['q'].items() if v]; h.write('%d %.17g %d\n'%(m,c['g'],len(q))+''.join('%d %.17g %s\n'%(len(t),v,' '.join(map(str,t))) for t,v in q))
for m in range(2,N+1):
    if m>L[-1]: break
    S=np.repeat(S,2,axis=0); S[1::2,O[m-1]]=-1; tot+=w*len(S)
    if len(S)>pop: q=rng.choice(len(S),pop,replace=False); w*=len(S)/pop; S=S[q]
    if m in L:
        best=None; A=S
        for it in range(2):
            c=s.solve(O[:m],A); v=ev(c,S); k=(v<=T); 
            if c['er']<1. and (best is None or k.sum()<best[1].sum()): best=(c,k,v)
            if k.sum()<30 or c['er']>1.: break
            A=S[k]
        if best is None: print('  level',m,c['status'],'residual',c['er'],'skipped',flush=True); continue
        c,k,v=best; out.append((m,c)); dump(); S=S[k]; print('  level',m,c['status'],'residual %.1e'%c['er'],'mean bound %.0f'%v.mean(),'kept %.4f'%k.mean(),'steps so far %.2e'%tot,'open %.2e'%(w*len(S)),'%.0fs'%(time.time()-t0),flush=True)
        if len(S)==0: break
print(nm,'estimated steps %.2e'%tot,'certificates',len(out),'%.0fs'%(time.time()-t0),flush=True)
