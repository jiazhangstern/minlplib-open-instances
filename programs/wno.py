"""waterno2_T: split into periods.  Periods = components after dropping x_a=x_b rows; report which of those rows link two periods."""
import sys,json; from show import *; import networkx as nx, collections
def rowvars(P,k):
    v=set(j for j,c in P.J[k].items() if c); st=[P.con[k]] if P.con[k] else []
    while st:
        e=st.pop()
        if e[0]=='v': v.add(e[1]) if e[1]<P.n else st.append(P.ce[e[1]-P.n])
        elif e[0]!='n': st+=[a for a in e[1:] if isinstance(a,tuple)]
    return v
def split(P):
    R=[rowvars(P,k) for k in range(P.m)]; eq=[k for k in range(P.m) if len(R[k])==2 and (not P.con[k] or P.con[k][0]=='n') and P.cl[k]==P.cu[k]==0 and sorted(float(c) for c in P.J[k].values() if c)==[-1.,1.]]; E=set(eq)
    g=nx.Graph(); g.add_nodes_from(range(P.n)); [g.add_edge(u,w) for k in range(P.m) if k not in E for v in [sorted(R[k])] for u,w in zip(v,v[1:])]
    cs=sorted(nx.connected_components(g),key=min); big=[c for c in cs if len(c)>50]; return R,eq,cs,big
if __name__=='__main__':
    for nm in sys.argv[1:]:
        P=read(nm); R,eq,cs,big=split(P); lab={j:i for i,c in enumerate(cs) for j in c}; T=[i for i,c in enumerate(cs) if len(c)>50]; X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); og=P.g if isinstance(P.g,dict) else {j:c for j,c in enumerate(P.g) if c}
        print(nm,'components',[len(c) for c in cs],'UB',round(objective(P,X),4),'cost per period',[round(sum(c*X[j] for j,c in og.items() if j in cs[i]),2) for i in range(len(cs))])
        L=collections.Counter(tuple(sorted((lab[a],lab[b]))) for k in eq for a,b in [sorted(R[k])]); print(' links',{k:v for k,v in L.items() if k[0]!=k[1]})
        for k in eq:
            a,b=sorted(R[k]); 
            if lab[a]!=lab[b] and (lab[a]==T[0] or len(cs[lab[a]])<50 or len(cs[lab[b]])<50) and nm==sys.argv[1]: print('  row',k,P.vn[a],'(p%d)'%lab[a],P.vn[b],'(p%d)'%lab[b],'value',round(X[a],4),'bounds',(P.lb[a],P.ub[a]),(P.lb[b],P.ub[b]))
        if nm==sys.argv[1]:
            for i,c in enumerate(cs):
                if len(c)<50: print(' small component',[(P.vn[j],P.lb[j],P.ub[j],round(X[j],4)) for j in c])
            for k in (481,487,493): print(' tank row',k,{P.vn[j]+'(p%d)'%lab[j]:(float(c),round(X[j],4)) for j,c in P.J[k].items() if c})
        # are the periods identical apart from data?
        sig=[]
        for i in T:
            ks=[k for k in range(P.m) if k not in set(eq) and lab[min(R[k])]==i]; sig.append((len(ks),round(sum(abs(P.cl[k]) for k in ks if abs(P.cl[k])<1e9),4),round(sum(abs(float(c)) for k in ks for c in P.J[k].values()),3),round(sum(float(og.get(j,0)) for j in cs[i]),4)))
        print(' signature (rows, |rhs|, |coef|, |cost|)',sig[:12])
