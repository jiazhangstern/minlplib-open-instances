"""ex8_1_5 without a solver: f = 4x^2 - 2.1x^4 + x^6/3 + xy - 4y^2 + 4y^4 (coefficients read from the library file) is above LIM everywhere. Exact rational arithmetic.
Outside |x|<=3, |y|<=2: f >= p(x)+q(y) with xy >= -(x^2+y^2)/2. Inside: boxes, mean-value and natural interval bounds in rationals."""
from fractions import Fraction as Q; import heapq,time
from show import read,s; P=read('ex8_1_5'); print('model',P.n,P.m,s(P.obj),dict(P.g),P.lb,P.ub)
c2,c4,c6=Q(4),Q(-21,10),Q('0.333333333333333'); LIM=Q('-1.0316285'); t0=time.time()
def sq(a,b): lo=Q(0) if a<=0<=b else min(a*a,b*b); return lo,max(a*a,b*b)
def mul(a,b): v=[a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]]; return min(v),max(v)
add=lambda *I:(sum(i[0] for i in I),sum(i[1] for i in I)); sc=lambda k,i:(k*i[0],k*i[1]) if k>=0 else (k*i[1],k*i[0])
def low(x,y):
    X2,Y2=sq(*x),sq(*y); u=X2
    g=(add((c2,c2),sc(c4,u),sc(c6,mul(u,u)))); nat=add(mul(u,g),mul(x,y),mul(Y2,add((Q(-4),Q(-4)),sc(Q(4),Y2))))[0]
    mx,my=(x[0]+x[1])/2,(y[0]+y[1])/2; f=c2*mx**2+c4*mx**4+c6*mx**6+mx*my-4*my**2+4*my**4
    dx=add(mul(x,add((2*c2,2*c2),sc(4*c4,u),sc(6*c6,mul(u,u)))),y); dy=add(x,mul(y,add((Q(-8),Q(-8)),sc(Q(16),Y2)))); hx,hy=(x[1]-x[0])/2,(y[1]-y[0])/2; mv=f-max(abs(dx[0]),abs(dx[1]))*hx-max(abs(dy[0]),abs(dy[1]))*hy
    return max(nat,mv)
# outside: p(x)=3.5x^2-2.1x^4+x^6/3, q(y)=-4.5y^2+4y^4; with u=x^2: p=u(3.5-2.1u+u^2/3); minimum of the bracket at u=3.15: 3.5-3.3075=0.1925>0 so p>=0; q>=-(4.5)^2/16=-1.265625
br=Q(35,10)-Q(21,10)**2/(4*c6); assert br>0; qmin=-Q(9,2)**2/16
assert Q(9)*(Q(35,10)-Q(21,10)*9+81*c6)+qmin>LIM and 9>=Q(315,100)          # |x|>=3: p increasing in u for u>=9 (bracket increasing for u>=3.15)
assert -Q(9,2)*4+4*16>LIM and 4>=Q(9,16)                                         # |y|>=2: q increasing in y^2 for y^2>=9/16, p>=0
st=[((Q(-3),Q(3)),(Q(-2),Q(2)))]; n=0; w=Q(1)
while st:
    x,y=st.pop(); n+=1
    if low(x,y)>LIM: continue
    assert n<400000
    if x[1]-x[0]>=y[1]-y[0]: m=(x[0]+x[1])/2; st+=[((x[0],m),y),((m,x[1]),y)]; w=min(w,x[1]-x[0])
    else: m=(y[0]+y[1])/2; st+=[(x,(y[0],m)),(x,(m,y[1]))]; w=min(w,y[1]-y[0])
print('PROVED f >',float(LIM),'boxes',n,'smallest width',float(w),'listed best -1.031628453, gap %.1e'%((1.0316285-1.031628453)/1.031628453),'%.0fs'%(time.time()-t0))
