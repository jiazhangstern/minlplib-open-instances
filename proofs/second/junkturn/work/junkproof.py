"""junkturn: exact proof of infeasibility.  Every number is read as the exact decimal/double of the .nl file (Fraction)."""
import sys; sys.path[:0]=['work','.']
from show import *; from fractions import Fraction as Fr
P=read('junkturn'); n=P.n; m=P.m
def bil(e):
    st=[(e,1)]; out={}
    while st:
        e,sg=st.pop(); o=e[0]
        if o=='+': st+=[(a,sg) for a in e[1:]]
        elif o=='neg': st.append((e[1],-sg))
        else:
            assert o=='*'; c=Fr(sg); vs=[]; q=[e]
            while q:
                a=q.pop()
                if a[0]=='*': q+=[a[1],a[2]]
                elif a[0]=='n': c*=Fr(str(a[1]))
                else: assert a[0]=='v'; vs.append(a[1])
            k=tuple(sorted(vs)); assert len(k)==2; out[k]=out.get(k,0)+c
    return out
# a row "prev_i - new_i + sum a*new_j*omega = 0".  new_i has linear coefficient -1, prev_i +1, no other linear term
rows={}
for k in range(m):
    L={j:c for j,c in P.J[k].items() if c}
    if len(L)==2 and sorted(L.values())==[-1.,1.]:
        assert P.cl[k]==P.cu[k]==0; new=[j for j in L if L[j]==-1][0]; prev=[j for j in L if L[j]==1][0]; rows[new]=(prev,bil(P.con[k]),k)
print('quaternion rows',len(rows))
fixed={j:Fr(repr(P.lb[j])) for j in range(n) if P.lb[j]==P.ub[j]}
# group rows into steps: the four 'new' variables whose bilinear terms share the same omegas
step={}
for i,(p,b,k) in rows.items():
    qs=set(); [qs.update(t) for t in b]; step.setdefault(frozenset(qs),set()); step[frozenset(qs)].add(i)
groups={}
for i,(p,b,k) in rows.items():
    # variables multiplying: new quaternion entries are keys of rows
    ks={v for t in b for v in t if v in rows and v!=i}; groups.setdefault(frozenset(ks|{i}),[]).append(i)
print('steps',len(groups),'rows per step',{len(v) for v in groups.values()},'quaternion entries per step',{len(k) for k in groups})
nxt={}; A=set(); bad=0
for S,I in groups.items():
    S=sorted(S); assert sorted(I)==S and len(S)==4; om=set(); M={}
    for i in S:
        for (u,v),c in rows[i][1].items(): 
            q,w=(u,v) if u in S else (v,u); assert q in S and w not in S; om.add(w); assert (i,q) not in M; M[i,q]=(c,w)
    # new - Omega(w) new = prev, Omega skew: M[i,q] = -M[q,i] with the same omega and M[i,i]=0
    assert len(om)==3 and all((q,i) in M and M[q,i]==(-c,w) and i!=q for (i,q),(c,w) in M.items()) and len(M)==12
    pr=tuple(rows[i][0] for i in S); nxt[frozenset(pr)]=(frozenset(S),{rows[i][0]:i for i in S}); A|={abs(c) for c,w in M.values()}
print('all steps skew-symmetric; |coefficients|',{str(a) for a in A})
# chain from the first quaternion to the last
news={s for s,_ in nxt.values()}; start=[p for p in nxt if p not in news]; assert len(start)==1; cur=start[0]; c=0; first=cur
while cur in nxt: cur=nxt[cur][0]; c+=1
print('chain length',c,'start',[ (P.vn[j],str(fixed.get(j))) for j in sorted(first)],'end',[(P.vn[j],str(fixed.get(j))) for j in sorted(cur)])
n0=sum(fixed[j]**2 for j in first); n1=sum(fixed[j]**2 for j in cur); print('|q_start|^2 =',n0,'  |q_end|^2 =',n1,'=',float(n1),' end > start:',n1>n0,' excess',float(n1-n0))
print('skew => prev.prev = new.new + |Omega new|^2 >= new.new, so the end norm cannot exceed the start norm: INFEASIBLE' if n1>n0 else 'no conclusion')
# least tolerance that could hide it: residual r per row, |r|<=d: |new|<=|prev|+|r|_2 -> sqrt(n1)-sqrt(n0) <= steps*2*d
print('any point must violate some row by at least',(float(n1)**.5-float(n0)**.5)/(2*c))
X=[solx(P,d) for d in readsol(P.name).values()]
for x in X[-1:]: print('check of the identity on a listed point, step norms non-increasing up to its residuals:',objective(P,x),violation(P,x))
