"""cont6-qq, exact certificate.
Rows (all = 0, states y>=0, controls u in [1.4,1.6]):  interior i:  a_i y_i - sum_j c_ij y_j + q y_i^2 + r u_i y_i = 0  (c_ij>=0, q,r>0);  boundary b: y_b = sum_j c_bj y_j  (c_bj>=0).
Claim: y<=Y for any Y>0 with  a_i Y_i - sum c_ij Y_j + q Y_i^2 + r*1.4*Y_i >= 0  and  Y_b >= sum c_bj Y_j.
Proof: t=max y/Y, suppose t>1, attained at node k.  Boundary node: the ratio is attained at a node feeding it, and following the feeds ends at an interior node (checked: acyclic).  Interior node i:
0 = row_i >= t(a_i Y_i - sum c_ij Y_j) + q t^2 Y_i^2 + r u_i t Y_i >= t q Y_i^2 (t-1) + r t Y_i (u_i-1.4) > 0, contradiction.
Model as written: 198 boundary rows read 0.005 y_j - y_A + y_B = 0 with the SAME A,B, and y_B = 0.995 y_A, so y_j = y_A for 198 interior states j.  Their interior rows then only define 198 boundary states that occur nowhere else;
those rows are dropped (a relaxation).  If the maximal ratio is attained at such a j it is also attained at A (Y_j=Y_A), whose own row is kept.
Then objective = sum p u_i^2 - s u_i y_i >= sum min_u (p u^2 - s u Y_i), and 2 p u > s Y_i on [1.4,1.6], so the minimum is at u=1.4."""
from cont6 import *; from fractions import Fraction as F; from ledger import rec
R=lambda v:F(repr(float(v))); t0=time.time(); Ys=set(Y); Us=set(U); LO=F('1.4')
assert all(P.lb[j]==1.4 and P.ub[j]==1.6 for j in U) and all(P.lb[j]==0 and P.ub[j]>=6 for j in Y) and P.sense=='min'
yb,_,_=solve(np.full(len(U),1.4),y0+.01); inter={}; bnd=[]
for k in range(P.m):
    p={t:R(c) for t,c in full_poly(P,k).items()}; assert P.cl[k]==P.cu[k]==0 and () not in p; q2=[t for t in p if len(t)==2]
    if q2:
        sq=[t for t in q2 if t[0]==t[1]]; cr=[t for t in q2 if t[0]!=t[1]]; assert len(sq)==len(cr)==1; i=sq[0][0]; u=[v for v in cr[0] if v in Us]; assert len(u)==1 and set(cr[0])=={i,u[0]} and i in Ys and p[sq[0]]>0 and p[cr[0]]>0
        lin={t[0]:c for t,c in p.items() if len(t)==1}; assert set(lin)<=Ys and lin[i]>0 and all(c<0 for j,c in lin.items() if j!=i) and i not in inter; inter[i]=(lin.pop(i),{j:-c for j,c in lin.items()},p[sq[0]],p[cr[0]],u[0])
    else: assert all(len(t)==1 and t[0] in Ys for t in p); bnd.append({t[0]:c for t,c in p.items()})
assert len(inter)==len(U)==len({v[4] for v in inter.values()}) and len(inter)+len(bnd)==len(Y)
tri=[b for b in bnd if len(b)==3]; A_,B_=set.intersection(*[set(b) for b in tri]); 
if not any(set(b)=={A_,B_} and b[B_]/b[A_]==-1/F('0.995') for b in bnd): A_,B_=B_,A_
rAB=[b for b in bnd if set(b)=={A_,B_} and -b[A_]/b[B_]==F('0.995')]; assert len(rAB)==1; tied=[]
for b in tri: j=(set(b)-{A_,B_}).pop(); assert b[j]/b[B_]==F('0.005') and b[A_]==-b[B_] and j in inter; tied.append(j)       # 0.005 y_j = y_A - y_B = 0.005 y_A
assert len(set(tied))==len(tri)==198 and A_ in inter and A_ not in tied; bnd=[b for b in bnd if len(b)!=3]; allint=dict(inter); kept={i:v for i,v in inter.items() if i not in set(tied)}; feed=set().union(*[set(v[1]) for v in kept.values()])
# each remaining boundary row must define one non-interior state as a nonnegative combination of states already defined
known=set(inter); order=[]; left=list(range(len(bnd)))
while left:
    nx=[]
    for b in left:
        un=[j for j in bnd[b] if j not in known]
        if len(un)==1:
            j=un[0]; s=bnd[b][j]; c={a:-w/s for a,w in bnd[b].items() if a!=j}; assert all(w>=0 for w in c.values()) and any(w>0 for w in c.values()); known.add(j); order.append((j,c))
        else: nx.append(b)
    assert len(nx)<len(left),('boundary rows not triangular',len(nx)); left=nx
free=Ys-known; assert len(free)==198 and not(free&feed) and not any(free&set(b) for b in bnd); print('structure verified: tied states',len(tied),'free boundary states',len(free),'interior rows used',len(kept),'boundary',len(order),'%.0fs'%(time.time()-t0),flush=True)
hat={j:F(float(v))*(1+F(1,10**8)) for j,v in zip(Y,yb) if j in inter}
for j in tied: hat[j]=hat[A_]
for j,c in order: hat[j]=sum(w*hat[a] for a,w in c.items())           # exact, so Y_b >= sum holds with equality
assert all(v>0 for v in hat.values()); mn=min(a*hat[i]-sum(w*hat[j] for j,w in c.items())+q_*hat[i]**2+r_*LO*hat[i] for i,(a,c,q_,r_,u) in kept.items()); print('smallest supersolution residual',float(mn),flush=True); assert mn>=0
ob={t:R(c) for t,c in full_poly(P).items()}; dual=F(0); used=set(); HI=F('1.6')
for i,(a,c,q_,r_,u) in inter.items():
    p_=ob.pop((u,u)); s_=-ob.pop(tuple(sorted((i,u)))); assert p_>0 and s_>0 and 2*p_*LO>=s_*hat[i]; dual+=p_*LO**2-s_*LO*hat[i]
assert not ob,list(ob.items())[:3]
d=float(dual)-1e-15; x=np.zeros(P.n); x[U]=1.4; x[Y]=yb; print('exact lower bound',float(dual),'my point',objective(P,list(x)),'viol %.1e'%violation(P,list(x)),'%.0fs'%(time.time()-t0))
z=rec('cont6-qq',d,'exact','every control at its lower bound is optimal: discrete comparison principle bounds the state by a supersolution, then the objective increases in each control; all hypotheses checked in rational arithmetic',x=list(x),optimal=True); print({k:z.get(k) for k in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
