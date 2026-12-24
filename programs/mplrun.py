"""all slot patterns of one instance (modulo rotation). args: name factor procs"""
from mplb import *; import time,multiprocessing as mp,pickle
def rot(t,k): return t[k:]+t[:k]
def patterns(I):
    K=I.K; nm=I.nm; A=cyc(K,3,True); Tn=lambda s:sum(isinstance(a,tuple) for a in s); allp=cyc(K,3)
    ok=lambda s:len({a for a in s if not isinstance(a,tuple)})==3
    A=[a for a in A if ok(a)]; seen=set(); R=[]
    for a in A:
        c=min((rot(a,k) for k in range(K)),key=str)
        if c not in seen: seen.add(c); R.append(c)
    if nm=='multiplants_stg1': return [(a,b) for a in R for b in A]
    pairs=[(a,b) for a in allp for b in allp if Tn(a)+Tn(b)<=3 and len({x for s in (a,b) for x in s if not isinstance(x,tuple)})==3]
    if nm=='multiplants_stg1a': return [(a,b,c) for c in R for a,b in pairs]
    return [(c,a,b) for c in R for a,b in pairs]
def work(a):
    nm,lam,L=a; I=Inst(nm); out=[]; n=0; bad={}
    for p in L:
        r=solve(I,p,lam); n+=r[2]; bad[r[0]]=bad.get(r[0],0)+1
        if r[0] in('open','limit'): out.append((r[1]/(r[3][0] if r[3] is not None else 1),p,r[0],None if r[3] is None else r[3][0]))
    return bad,n,out
if __name__=='__main__':
    nm,f,np_=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); LV={'multiplants_stg1':355.086638664495,'multiplants_stg1a':390.965522260765,'multiplants_stg1b':471.749646364385}; lam=LV[nm]*f; I=Inst(nm); PT=patterns(I); t=time.time(); print(nm,'patterns',len(PT),'threshold',lam,flush=True)
    ch=[PT[i::400] for i in range(400)]; tot={};N=0;O=[]
    with mp.Pool(np_) as po:
        for b,n,o in po.imap_unordered(work,[(nm,lam,c) for c in ch if c]):
            N+=n;O+=o
            for k,v in b.items(): tot[k]=tot.get(k,0)+v
    O.sort(key=lambda a:-a[0]); pickle.dump(O,open('runs/op/%s_open.pkl'%nm,'wb')); print('result',tot,'nodes',N,'open',len(O),'%.0fs'%(time.time()-t)); print('largest excess rates',[round(a[0],3) for a in O[:8]]); [print(a) for a in O[:4]]
