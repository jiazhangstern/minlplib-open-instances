"""make the slope of a free variable that sits in exactly two linear rows (coefficients +-1) exactly zero by equating the two multipliers, then recompute the Lagrangian bound"""
import sys; nm=sys.argv[1]; names=sys.argv[2:]; sys.argv=['x']; from kktcert import *
P=read(nm); Z=np.load('runs/kktcert_%s.npz'%nm); l=Z['l'].copy(); y=Z['y']; sg=1 if P.sense=='min' else -1; og=P.g if isinstance(P.g,dict) else dict(enumerate(P.g))
CO=collections.defaultdict(list); [CO[j].append(k) for k in range(P.m) for j in rowvars(P,k)]
h=nx.Graph(); cand=[]
for j in range(P.n):
    ks=CO[j]
    if P.lb[j]<-1e19 and P.ub[j]>1e19 and len(ks)==2 and not og.get(j):
        c=[float(P.J[k].get(j,0)) for k in ks]
        inlin=all(j not in (rowvars(P,k) if False else set(NV[k])) for k in ks) if 'NV' in globals() else None
        if abs(c[0])==1 and abs(c[1])==1: h.add_edge(ks[0],ks[1],s=-c[0]/c[1]); cand.append(j)
def nlvars(t,o):
    if t[0]=='v': o.add(t[1])
    elif t[0]!='n': [nlvars(q,o) for q in t[1:]]
    return o
NL={k:nlvars(P.con[k],set()) if P.con[k] else set() for k in h.nodes}
cand=[j for j in cand if all(j not in NL[k] for k in CO[j])]; h=nx.Graph(); [h.add_edge(CO[j][0],CO[j][1],s=-float(P.J[CO[j][0]][j])/float(P.J[CO[j][1]][j])) for j in cand]
mv=0.; con=0
for comp in nx.connected_components(h):
    r=max(comp,key=lambda k:h.degree(k)); new={r:l[r]}
    for u,w in nx.bfs_edges(h,r): new[w]=new[u]*h[u][w]['s']
    con+=sum(abs(new[a]*h[a][b_]['s']-new[b_])>0 for a,b_ in h.subgraph(comp).edges)
    for k,v in new.items(): mv=max(mv,abs(v-l[k])); l[k]=v
print('free variables equated',len(cand),'row groups',nx.number_connected_components(h),'largest multiplier change %.1e'%mv,'inconsistent links',con)
names=[P.vn[j] for j in cand]
for k in range(P.m):
    if l[k]>0 and P.cu[k]>1e19: l[k]=0.
    if l[k]<0 and P.cl[k]<-1e19: l[k]=0.
bad=[k for k in range(P.m) if P.con[k] and P.con[k][0]!='n' and l[k] and len(curv(P.con[k],P))<2 and ('cvx' if l[k]>0 else 'ccv') not in curv(P.con[k],P)]
side=np.array([P.cl[k] if P.cl[k]==P.cu[k] else (P.cu[k] if l[k]>0 else P.cl[k] if l[k]<0 else 0.) for k in range(P.m)],float); z,ff,g,cv=build(P); La=sg*ff+ca.dot(ca.DM(l),ca.vertcat(*g)-ca.DM(side)); v,d=ca.Function('F',[z],[La,ca.gradient(La,z)])(y); v=float(v); d=np.array(d).ravel(); lb=np.array(P.lb,float); ub=np.array(P.ub,float); tot=v; inf=[]
for j in range(P.n):
    if d[j]>0: 
        if lb[j]>-1e19: tot+=d[j]*(lb[j]-y[j])
        else: inf.append(j)
    elif d[j]<0:
        if ub[j]<1e19: tot+=d[j]*(ub[j]-y[j])
        else: inf.append(j)
np.savez('runs/kktcert_%s.npz'%nm,y=y,l=l,d=d,tot=tot,inf=np.array(inf,int)); print(nm,'non-convex rows',len(bad),'bound before unbounded directions',tot,'unbounded directions',len(inf),'fixed ones still sloped',[(n,d[P.vn.index(n)]) for n in names if d[P.vn.index(n)]])
