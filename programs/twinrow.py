"""twinrow.py base v big : exact check that every row, bound and objective term of base+v appears in base+big after matching columns => bound(v) valid for big"""
import sys; from pool2 import *
b,v,big=sys.argv[1:4]; M,mp=triple(b); V=['pq','stp','tp']
Pv,Pb=M[v][0],M[big][0]
def prod(P):
    D={}; other=[]
    for k in range(P.m):
        e=P.con[k]; lin={j:float(c) for j,c in P.J[k].items() if c}
        t=e; sg=1
        while t and t[0]=='neg': t=t[1]; sg=-sg
        if t and t[0]=='*' and t[1][0]=='v' and t[2][0]=='v' and len(lin)==1 and P.cl[k]==P.cu[k]==0 and sg==-1 and list(lin.values())==[1.0]: D.setdefault(next(iter(lin)),[]).append(frozenset((t[1][1],t[2][1])))
        else:
            assert not t or t[0]=='n',(k,s(e)); c0=float(t[1])*sg if t else 0.; other.append((frozenset(lin.items()),float(P.cl[k])-c0,float(P.cu[k])-c0))
    return D,other
from show import s
Dv,Ov=prod(Pv); Db,Ob=prod(Pb); pq2=lambda w,j:mp[w][j]
flow={mp[v][j]:mp[big][j] for j in mp['pq']} if v!='pq' else {j:mp[big][j] for j in mp[big]}
flow={a:c for a,c in flow.items()}; ws=[w for w in Dv]; assert all(w in flow for w in ws),'product columns outside flow map'
cand={}                                            # columns of factors: intersect candidates over all products
Ob_=set(Ob); one=lambda O:{j for L,l,u in O if l==u==1 and {c for _,c in L}=={1.0} for j,_ in L}; ov,ob=one(Ov),one(Ob)
for w in ws:
    pr=[p for p in Db.get(flow[w],[])]; al=set().union(*pr)
    for f in Dv[w][0]: al2={p for p in al if (p in ob)==(f in ov)}; cand[f]=cand.get(f,al2)&al2
for _ in range(50):
    ch=False
    for w in ws:
        x,y=tuple(Dv[w][0]); pr=Db[flow[w]]
        nx_={p for p in cand[x] if any(p in q and (q-{p})&cand[y] for q in pr)}; ny_={p for p in cand[y] if any(p in q and (q-{p})&cand[x] for q in pr)}
        if nx_!=cand[x] or ny_!=cand[y]: cand[x],cand[y]=nx_,ny_; ch=True
    if not ch: break
amb=[f for f in cand if len(cand[f])!=1]; print(b,v,'->',big,'factors',len(cand),'ambiguous',len(amb),'empty',sum(not cand[f] for f in cand))
full=dict(flow); full.update({f:next(iter(c)) for f,c in cand.items() if len(c)==1}); miss=[j for j in range(Pv.n) if j not in full]
okp=sum(frozenset(full[z] for z in Dv[w][0]) in Db[full[w]] for w in ws if all(z in full for z in Dv[w][0]))
R=[(frozenset((full.get(j,-1),c) for j,c in L),l,u) for L,l,u in Ov]; okl=[r in Ob_ for r in R]
bd=sum(not(Pb.lb[full[j]]>=Pv.lb[j] and Pb.ub[full[j]]<=Pv.ub[j]) for j in full); g=lambda P:{j:float(c) for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}
print('columns',Pv.n,'mapped',len(full),'one-to-one',len(set(full.values()))==len(full),'missing',len(miss)); print('product rows matched',okp,'of',sum(len(x) for x in Dv.values()),'| linear rows matched',sum(okl),'of',len(okl),'| looser bounds in',big,bd,'| objective equal',{full[j]:c for j,c in g(Pv).items()}==g(Pb))
for r,o in list(zip(R,okl)):
    if not o: print('   unmatched',str(r)[:200]); break
