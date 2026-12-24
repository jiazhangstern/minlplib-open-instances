"""LNS on the component model: python gabl.py NAME SECONDS SEED SUB K   (free binaries touching K random tanks, or a time window)"""
import sys; sys.path[:0]=['work']; from gabm import *
nm,tl,seed,sub,K=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5]); t0=time.time(); g=G(nm); P=g.P; rng=np.random.default_rng(seed); fn='work/sol/%s.sol'%nm
X=[solx(P,d) for d in readsol(nm).values()]; X=[x for x in X if violation(P,x)<1e-6]
def load(): return solx(P,{l.split()[0]:float(l.split()[1]) for l in open(fn) if len(l.split())>=2})
if os.path.exists(fn): X.append(load())
x=max(X,key=lambda x:objective(P,x)); best=objective(P,x); print('start',best,violation(P,x),flush=True)
# node -> tank chain
tank={}; 
for z,L,c0,It,up,init,C in g.nodes:
    own=[v for f,(k,v) in up.items() if k=='node' and L[f]>0]; tank[z]=tank[own[0]] if own and own[0] in tank else ('c',init) if init else None
ch=True
while ch:
    ch=False
    for z,L,c0,It,up,init,C in g.nodes:
        if tank[z] is None:
            own=[v for f,(k,v) in up.items() if k=='node' and L[f]>0]
            if own and tank.get(own[0]): tank[z]=tank[own[0]]; ch=True
tk=sorted(set(map(str,tank.values()))); lev={}
for _ in range(60):
    for z,L,c0,It,up,init,C in g.nodes:
        own=[v for f,(k,v) in up.items() if k=='node' and L[f]>0]; lev[z]=0 if not own else lev.get(own[0],-99)+1
# binaries: flow -> nodes
fnode={}
for z,L,c0,It,up,init,C in g.nodes:
    for f in L:
        if f!=It: fnode.setdefault(f,set()).add(z)
bn={}
for k in g.rest:
    r={j:v for j,v in P.J[k].items() if v}
    if len(r)==2:
        b=[j for j in r if j in g.B]; f=[j for j in r if j not in g.B]
        if len(b)==1 and len(f)==1: bn.setdefault(b[0],set()).update(fnode.get(f[0],set()))
print('tanks',len(tk),'levels',max(lev.values())+1,'binaries mapped',len(bn),'of',len(g.B),flush=True); T=max(lev.values())+1; it=0
def cleanup(sol,m):
    """exact forward simulation from flows"""
    V=m.data[0]; y=[0.]*P.n
    for j in V: y[j]=m.getSolVal(sol,V[j])
    for j in g.B: y[j]=float(round(y[j]))
    st={}; q=np.array(g.comp); ns=len(q)
    for z,L,c0,It,up,init,C in sorted(g.nodes,key=lambda r:lev[r[0]]):
        A=np.zeros(ns)
        if init: A[g.ci[init]]+=c0
        for f,(k,v) in up.items(): A=A-(L[f]*y[f])*(np.eye(ns)[g.ci[v]] if k=='const' else st[v])
        t=A.sum(); y[It]=max(0.,float(t)); 
        if t>1e-7: st[z]=A/t; con=q.T@st[z]
        else: st[z]=np.array([m.getSolVal(sol,v) for v in m.data[1][z]]); st[z]/=st[z].sum(); con=q.T@st[z]
        for k,c in enumerate(C): y[c]=min(max(float(con[k]),P.lb[c]),P.ub[c])
    return y
while time.time()-t0<tl:
    m=build(g,int(rng.integers(1e6))); m.hideOutput(); V=m.data[0]; k=max(1,int(K)); mode=rng.random()
    if mode<.6: S=set(rng.choice(len(tk),min(k,len(tk)),replace=False)); S={tk[i] for i in S}; fr={z for z in tank if str(tank[z]) in S}
    else: w=int(rng.integers(0,T)); fr={z for z in lev if lev[z] in (w,(w+1)%T) and (T>6 or rng.random()<.8)}
    n=0
    for b in g.B:
        if bn.get(b) and bn[b]&fr: n+=1; continue
        if b not in bn: continue
        m.chgVarLb(V[b],x[b]); m.chgVarUb(V[b],x[b])
    s,dev=warm(g,m,x); m.addSol(s); m.setParam('limits/time',sub); m.setParam('limits/gap',1e-6); m.setParam('numerics/feastol',1e-9); m.optimize(); it+=1; imp=False; st=m.getStatus()
    for z in m.getSols()[:4]:
        if m.getSolObjVal(z)<=best+1e-6: break
        y=cleanup(z,m); o,v=objective(P,y),violation(P,y)
        if v<=1e-9 and o>best+1e-6:
            best=o; x=y; imp=True
            if not os.path.exists(fn) or o>float(open(fn).readline().split()[1]):
                with open(fn,'w') as h: h.write('objvar %.15g\n'%o+''.join('%s %.17g\n'%(P.vn[j],y[j]) for j in range(P.n) if y[j]))
            print('  NEW',best,'viol %.1e'%v,'%.0fs'%(time.time()-t0),flush=True); break
        else: print('   candidate',m.getSolObjVal(z),o,'viol %.1e'%v,flush=True)
    if not imp and st in ('optimal','gaplimit'): K=min(len(tk),K+.34)
    elif not imp: K=max(1,K-.5)
    if it<5 or it%5==0: print('it',it,'mode %.1f'%mode,'K %.1f'%K,'free',n,st,'ub %.3f'%m.getDualbound(),'best',best,'%.0fs'%(time.time()-t0),flush=True)
print('LNS',nm,best,'its',it)
