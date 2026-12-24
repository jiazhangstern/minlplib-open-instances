import sys,pickle,os; sys.path[:0]=['work','.']
from show import *; import numpy as np, collections
from gab import lin_nl
P=read('telecomsp_nor_sun'); B=set(P.int); obj={j:c for j,c in P.g.items() if c}; O=sorted(obj); print('obj vars',len(O),O[0],O[-1],[P.vn[j] for j in O[:3]],[obj[j] for j in O[:6]],[obj[j] for j in O[51:57]]); 
rows=collections.defaultdict(list)
for k in range(P.m):
    r={j:c for j,c in P.J[k].items() if c}
    if P.con[k] and P.con[k][0]!='n':
        bl=[]; st=[(P.con[k],1.)]; ln=dict(r)
        while st:
            e,sg=st.pop(); o=e[0]
            if o=='+': st+=[(a,sg) for a in e[1:]]
            elif o=='neg': st.append((e[1],-sg))
            elif o=='v': ln[e[1]]=ln.get(e[1],0)+sg
            else:
                c=sg; vs=[]; q=[e]
                while q:
                    a=q.pop()
                    if a[0]=='*': q+=[a[1],a[2]]
                    elif a[0]=='n': c*=float(a[1])
                    else: vs.append(a[1])
                if len(vs)==1: ln[vs[0]]=ln.get(vs[0],0)+c
                else: bl.append((min(vs),max(vs),c))
        rows['q'].append((k,bl,ln,P.cu[k]))
    elif P.cl[k]==P.cu[k]: rows['e'].append((k,r,P.cl[k]))
    else: rows['i'].append((k,r,P.cl[k],P.cu[k]))
print({a:len(b) for a,b in rows.items()}); Os=set(O)
for q in (0,1,60,5150,5151,5201):
    k,bl,ln,u=rows['q'][q]; print(q,'bil',len(bl),bl[:4],'lin',list(ln.items())[:5],len(ln),'cap',[(j,c) for j,c in ln.items() if j in Os],u, 'coef sets',sorted({c for a,b,c in bl})[:6])
print('nodes: flow rows sizes',collections.Counter((len(r),c) for k,r,c in rows['e']).most_common(8)); k,r,c=rows['e'][0]; print(r,c); k,r,c=rows['e'][300]; print(r,c); print('ineq',rows['i'][0],rows['i'][1])
X=[solx(P,d) for d in readsol(P.name).values()]; X.sort(key=lambda x:objective(P,x)); print([(objective(P,x),violation(P,x)) for x in X[:3]]); x=X[0]; print('caps',[x[j] for j in O[:51]][:20],[x[j] for j in O[51:]][:20]); pickle.dump((dict(rows),obj,x,P.n,P.vn),open('work/tel.pkl','wb')); print('ones by block of 7956/3744...',sum(x[j] for j in B if j not in Os)); used=[j for j in sorted(B) if j not in Os and x[j]>.5]; print(np.histogram(used,bins=20))
