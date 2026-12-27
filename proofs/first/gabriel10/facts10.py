"""facts10.py NAME: checks from the .nl data every fact used for the component model (see README): python facts10.py gabriel10"""
import sys; sys.path[:0]=['work','.']; from gabm import *; from fractions import Fraction as Fr; from collections import Counter,defaultdict
nm=sys.argv[1]; P,B,cnt,N,nq,oth,lk=net(nm); S=states(N,nq); g=G(nm); mx=P.sense=='max'
rows={k:{j:v for j,v in P.J[k].items() if v} for k in oth}; byb=defaultdict(list)
for k,r in rows.items():
    for j in r:
        if j in B: byb[j].append(k)
nd={r[0]:r for r in g.nodes}; Cs=set(g.cloc)
# 1 quality rows are exactly the mass balance with qualities
err=0; tree=0
for (z,L,c0,D,rw,It),(z2,_,_,It2,up,init,C) in zip(S,g.nodes):
    assert z==z2 and It==It2 and L[It]>0
    a=Fr(L[It]); tree+=1
    for q,(bl,r,c) in enumerate(rw):
        d={}
        for x_,f,s in bl: assert f not in d; d[f]=(x_,Fr(s))
        s0=d[It][1]/a; assert s0!=0 and d[It][0]==C[q]
        for f in L:
            if f in d: assert d[f][1]==s0*Fr(L[f]); assert f==It or (up[f][0]=='node' and nd[up[f][1]][6][q]==d[f][0])
            else: assert up[f][0]=='const'; err=max(err,abs(float(Fr(r.get(f,0.))/s0/Fr(L[f])-Fr(up[f][1][q]))))
        assert set(r)<=set(L)-set(d); err=max(err,abs(float(Fr(c)/s0-(Fr(c0)*Fr(init[q]) if c0 else 0))))
print('quality rows match the balance; largest difference of a constant quality',err)
# 2 every flow in or out of a state has a binary, in and out exclude each other, nothing leaves an empty state
sw={}
for k,r in rows.items():
    if len(r)==2:
        b=[j for j in r if j in B]; f=[j for j in r if j not in B]
        if len(b)==1 and len(f)==1 and P.cu[k]==0 and r[f[0]]>0 and r[b[0]]<0: sw.setdefault(f[0],set()).add(b[0])
pack=set()
for k,r in rows.items():
    if P.cu[k]==1 and all(j in B and v==1 for j,v in r.items()): js=sorted(r); pack|={(a,b) for i,a in enumerate(js) for b in js[i+1:]}
bad=0; prs=0; none=0
for z,L,c0,It,up,init,C in g.nodes:
    inn=[f for f in L if f!=It and L[f]<0]; own=[f for f,(k,v) in up.items() if L[f]<0 and k=='node' and v in {w for _,(k2,w) in up.items() if False}]
    # current state row: L[It]*It + sum L[f] f = c0 ; positive L = leaves, negative = enters; previous inventory enters with the previous composition
    out=[f for f in L if f!=It and L[f]>0]; prev=[f for f in inn if f in {r[3] for r in g.nodes}]; ent=[f for f in inn if f not in prev]; assert len(prev)<=1
    for f in out:
        if up[f][0]=='const': assert c0 and up[f][1]==init and not prev,(z,f); continue      # first period: leaves with the known initial quality
        assert prev and nd[up[f][1]][3]==prev[0],(z,f)
        if f not in sw: none+=1; continue
        for e in ent:
            prs+=1
            if e not in sw or not any((min(a,b),max(a,b)) in pack for a in sw[f] for b in sw[e]): bad+=1
print('states',len(g.nodes),'in/out pairs',prs,'without exclusion',bad,'outflows without binary',none,'packing pairs',len(pack))
# 3 binaries can be switched off when their flow is zero
nb=0; up_=Counter()
for b in B:
    if mx: assert P.g.get(b,0.)<=0
    for k in byb[b]:
        v=rows[k][b]; lo,hi=P.cl[k],P.cu[k]
        if v>0 and lo<=-1e19: continue            # smaller b is fine
        if v<0 and hi>=1e19: continue
        t='flow row' if len(rows[k])==2 and any(j not in B and j not in Cs for j in rows[k]) else 'quality row' if any(j in Cs for j in rows[k]) else 'other'; up_[t,len(rows[k])]+=1
print('rows in which a smaller binary is not harmless',dict(up_))
# 4 quality limits: with the binary off the row holds for every mixture; bounds of C
q=np.array(g.comp); w=0
for k in g.cb:
    r=rows[k]; c=[j for j in r if j in Cs]; b=[j for j in r if j not in Cs]; assert len(c)==1 and len(b)==1 and b[0] in B; z,kq=g.cloc[c[0]]; v=r[c[0]]*q[:,kq]; w=max(w,(v.max()-P.cu[k]) if P.cu[k]<1e19 else -9,(P.cl[k]-v.min()) if P.cl[k]>-1e19 else -9)
print('quality rows with the binary off: largest excess over all mixtures',w); t=Counter()
for z,L,c0,It,up,init,C in g.nodes:
    for k,c in enumerate(C): t[P.lb[c]<=q[:,k].min()+1e-9 and P.ub[c]>=q[:,k].max()-1e-9]+=1
print('bounds of the qualities implied by the mixtures',dict(t),'finite flow bounds',all(np.isfinite(P.ub[f]) and P.ub[f]<1e15 and P.lb[f]>=0 for r in g.nodes for f in r[1]))
# 5 the binary of a quality row belongs to the flow that leaves the state
u=0; n5=0
for k in g.cb:
    r=rows[k]; c=[j for j in r if j in Cs][0]; b=[j for j in r if j not in Cs][0]; z=g.cloc[c][0]; f=[f for f,s in sw.items() if b in s]; n5+=1; u+=not(len(f)==1 and any(f[0] in x[1] and x[4].get(f[0],(0,0))[1]==z for x in g.nodes))
print('quality rows',n5,'whose binary is not that of a flow leaving the state towards another state',u)
