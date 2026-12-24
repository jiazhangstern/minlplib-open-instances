# recorded: hvycrash
cd . && cat > hvy.py <<'EOF'
"""hvycrash: for each time step the row  -1/v - cos(g)/(D v^3) = 0  gives cos(g)/(D v^2) = -1, so the chain row  y_next = y + 4.37e-3*cos(g)/(D v^2)  is y_next = y - 4.37e-3.  Structural check on the model rows with exact fractions."""
from wno import *; from fractions import Fraction as F; from ledger import *
P=read('hvycrash'); og={j:c for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}; assert len(og)==1 and (not P.obj or float(P.obj[1])==0); goal,gc=next(iter(og.items())); assert float(gc)==1 and P.sense=='min'
def flat(t):            # product/quotient -> (sign, numerators, denominators, constant)
    if t[0]=='*': a=[flat(b) for b in t[1:]]; r=(1,[],[],F(1)); 
    elif t[0]=='/': a=[flat(t[1])]; d=flat(t[2]); a.append((d[0],d[2],d[1],1/d[3]))
    elif t[0]=='neg': s_,n,d,c=flat(t[1]); return (-s_,n,d,c)
    elif t[0]=='n': return (1,[],[],F(str(t[1])))
    else: return (1,[repr(t)],[],F(1))
    s_,n,d,c=1,[],[],F(1)
    for q in a: s_*=q[0]; n=n+q[1]; d=d+q[2]; c*=q[3]
    return (s_,sorted(n),sorted(d),c)
A=[];B={}
for k in range(P.m):
    assert P.cl[k]==P.cu[k]; t=P.con[k]; lin={j:F(str(c)) if not isinstance(c,float) else F(repr(c)) for j,c in P.J[k].items() if c}
    if t[0]=='+' and len(t)==3 and not lin:
        q=[flat(b) for b in t[1:]]; one=[z for z in q if not z[1]]; two=[z for z in q if z[1]]
        if len(one)==1 and len(two)==1 and one[0][0]==-1 and one[0][3]==1 and len(one[0][2])==1 and two[0][0]==-1 and two[0][3]==1:
            v=one[0][2][0]; d=list(two[0][2]); assert d.count(v)==3; d.remove(v); B[(tuple(two[0][1]),tuple(sorted(d)))]=k; assert P.cl[k]==0      # cos/(D v^2) = -1
    elif t[0] in '*/' : q=flat(t); A.append((k,lin,q)); assert P.cl[k]==0
nxt={}
for k,lin,q in A:
    assert (tuple(q[1]),tuple(q[2])) in B, k; step=q[0]*q[3]*(-1); neg=[j for j,c in lin.items() if c==-1]; pos=[j for j,c in lin.items() if c==1]; assert len(neg)==1 and len(pos)==len(lin)-1<=1; nxt[neg[0]]=(pos[0] if pos else None,step)       # x_neg = x_pos + step
v=F(0); j=goal; n=0
while j is not None: j,st=nxt[j]; v+=st; n+=1
print('chain rows',len(A),'matching balance rows',len(B),'steps used',n,'objective forced to',v,'=',float(v))
X=min([solx(P,z) for z in readsol('hvycrash').values()],key=lambda x:objective(P,x)); print('listed',objective(P,X)); assert abs(float(v)-objective(P,X))<1e-9
rec('hvycrash',float(v),'exact','Every feasible point has the same objective: the row -1/v - cos(g)/(D v^3) = 0 forces cos(g)/(D v^2) = -1 at each of the 50 steps, so the objective chain is 50 steps of -0.00437. Checked symbolically on the model rows with exact fractions (hvy.py).',primal=objective(P,X),x=X,optimal=True)
EOF
.venv/bin/python hvy.py; grep round runs/pindob.log | cut -c1-110; .venv/bin/python pindfin.py | tail -3; grep -v Cannot runs/gasdec81.log | tail -2 | cut -c1-200
