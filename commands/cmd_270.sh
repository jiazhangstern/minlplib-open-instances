# recorded: transswitch0300p, transswitch0300r
cd . && cat > prsame.py <<'EOF'
"""prsame.py polar rect : is the polar model the rectangular one plus extra rows?  compares lifted rows, voltage limits, discs, variable limits and cost after matching buses"""
from pock import *
a,b=sys.argv[1:3]; Pa,Pb=read(a),read(b); A,B=index(Pa,canon2(Pa)),index(Pb,canon2(Pb))
# bus map: match through the balance rows, which share generator columns, loads and flow order
print('n',Pa.n,Pb.n,'lines',len(A.W),len(B.W),'buses',len(A.bus),len(B.bus),'balances',len(A.bal),len(B.bal),'discs',len(A.disc),len(B.disc))
fa=sorted(A.pair); fb=sorted(B.pair); print('flow columns',len(fa),len(fb)); m=dict(zip(fa,fb)); C=collections.defaultdict(collections.Counter)
for f,g in m.items():
    pa,pb=A.pair[f],B.pair[g]
    if f in A.fb and g in B.fb: C[A.fb[f]][B.fb[g]]+=1
M={x:c.most_common(1)[0][0] for x,c in C.items()}; amb=sum(len(c)>1 for c in C.values()); print('bus map',len(M),'one-to-one',len(set(M.values()))==len(M),'conflicts',amb)
full=dict(m); 
for x,w in A.bus.items():
    if x in M: full[w]=B.bus[M[x]]
sg={}
for (x,y),(r,q) in A.W.items():
    if x in M and y in M:
        u,v=M[x],M[y]; s=1.
        if (u,v) not in B.W: u,v=v,u; s=-1.
        if (u,v) in B.W: full[r],full[q]=B.W[u,v]; sg[q]=s
rest=[v for v in range(Pa.n) if v not in A.volt and v not in full]; restb=[v for v in range(Pb.n) if v not in B.volt and v not in set(full.values())]; print('other columns',len(rest),len(restb)); full.update(zip(rest,restb))
def canonrow(l,lo,hi,mp=None):
    d={}
    for v,c in l.items(): d[mp[v] if mp else v]=c*(sg.get(v,1.) if mp else 1.)
    k=min(d); s=d[k]; d={v:c/s for v,c in d.items()}; lo,hi=(lo/s,hi/s) if s>0 else (hi/s,lo/s); return d,lo,hi
T=collections.defaultdict(list)
for r in B.L: d,l,h=canonrow(*r); T[tuple(sorted(d))].append((d,l,h))
def eq(x,y): return x==y or abs(x-y)<=1e-9*max(1,abs(x),abs(y))
used=0; missA=[]
for r in A.L:
    if any(v not in full for v in r[0]): missA.append(r); continue
    d,l,h=canonrow(*r,full); Q=T.get(tuple(sorted(d)),[]); hit=next((i for i,(e,p,q) in enumerate(Q) if all(eq(d[v],e[v]) for v in d) and eq(l,p) and eq(h,q)),None)
    if hit is None: missA.append(r)
    else: Q.pop(hit); used+=1
print('rows of rect model found in polar model',used,'of',len(B.L),'| extra rows in polar',len(missA)); left=[q for Q in T.values() for q in Q]; print('unmatched rect rows',left[:2])
bad=[(v,A.lo[v],A.hi[v],B.lo[w],B.hi[w]) for v,w in full.items() if v not in sg and v<A.n and (A.lo[v]<B.lo[w]-1e-9*max(1,abs(B.lo[w])) or A.hi[v]>B.hi[w]+1e-9*max(1,abs(B.hi[w])))]; print('columns with wider limits in polar',len(bad),bad[:3])
DA={frozenset(full[v] for v in vs):s for vs,s in A.disc}; DB={frozenset(vs):s for vs,s in B.disc}; print('discs equal',DA.keys()==DB.keys() and all(eq(DA[k],DB[k]) for k in DB)); oa={tuple(sorted(full[v] for v in t)):c for t,c in A.obj.items()}; ob={tuple(sorted(t)):c for t,c in B.obj.items()}; print('cost equal',{k for k,c in oa.items() if c}=={k for k,c in ob.items() if c} and all(eq(oa[k],ob[k]) for k in ob if ob[k]))
EOF
export OMP_NUM_THREADS=1; for p in "powerflow0300p powerflow0300r" "powerflow2383wpp powerflow2383wpr"; do echo "== $p"; perl -e 'alarm 100; exec @ARGV' .venv/bin/python prsame.py ${=p} 2>&1 | tail -10 | cut -c1-330; done
.venv/bin/python - <<'EOF'
from ledger import *
for n,o in (('transswitch0300p',19),('transswitch0300r',21)):
    r=rec(n,float('inf'),'numeric-cert','infeasible: branching on the switches around one overloaded bus; %d nodes, each closed by a cone-relaxation infeasibility certificate re-evaluated from the raw rows; repeated with a semidefinite relaxation (swbb.py)'%o); r['infeasible']=True; r['closed']=True; json.dump(r,open(RES+n+'.json','w'),indent=1)
EOF
tail -n 2 runs/pf2383_sdp.log
