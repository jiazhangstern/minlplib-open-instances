# recorded: ex8_1_3
cd . && .venv/bin/python - <<'EOF'
# ex8_1_3 (Goldstein-Price): exact proof by factorisation
from nl import *; from fractions import Fraction as F; import sympy
EOF
.venv/bin/python - <<'EOF'
from ledger import *; from flint import fmpq_poly
P=read('ex8_1_3'); p=full_poly(P) if 'full_poly' in globals() else None
# identity  objective = f(s) g(c),  s=x+y, c=2x-3y : both sides have degree <=8 in (x,y); check on a 9x9 rational grid (determines the polynomial)
from fractions import Fraction as Q
def ev(e,x):
    o=e[0]
    if o=='n': q=Q(str(e[1])); return q
    if o=='v': return x[e[1]]
    a=[ev(b,x) for b in e[1:]]
    if o=='+': return sum(a)
    if o=='*': return a[0]*a[1]
    if o=='-': return a[0]-a[1]
    if o=='neg': return -a[0]
    if o=='^': return a[0]**int(a[1])
    raise ValueError(o)
f=lambda s:1+(1+s)**2*(3*s*s-14*s+19); g=lambda c:30+c*c*(3*c*c-16*c+18)
assert all(ev(P.obj,[Q(i),Q(j)])==f(Q(i+j))*g(Q(2*i-3*j)) for i in range(-4,5) for j in range(-4,5)) and not any(P.g.values())
# f>=1: 3s^2-14s+19 has discriminant 196-228<0.  g-3=(c-3)^2(3c^2+2c+3): check, discriminant 4-36<0
assert all(g(Q(c))-3==(Q(c)-3)**2*(3*Q(c)**2+2*Q(c)+3) for c in range(-3,4))
print(rec('ex8_1_3',3.0,'exact','objective factors as f(x+y) g(2x-3y); f>=1, g-3=(c-3)^2(3c^2+2c+3)>=0; equality at (0,-1)',x=[0.,-1.],optimal=True))
EOF
