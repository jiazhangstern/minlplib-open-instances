# recorded: arki0021
cd . && sed -i '' "s/(not P.con\[k\] or P.con\[k\]==('n','0')) for k/(not P.con[k] or (P.con[k][0]=='n' and float(P.con[k][1])==0)) for k/" arki18.py && .venv/bin/python arki18.py 2>&1 | tail -6 | cut -c1-300
cat > arki21.py <<'EOF'
"""arki0021: max sum_j c_j log(al(u) x_j/(k_j+x_j)+100-u) + sum_i d_i log(e_i-g_i u),  u=sum x_j<=100, x_j>=5e-5, al(u)=.77(3115.6025+u).
For fixed u concave in x.  For an interval [u0,u1] and any multiplier l: value <= sum_j max_x[c_j log(al(u1)x/(k+x)+100-u0)-l x] + max(l u0,l u1) + sum_i d_i log(e_i-g_i u0)."""
from nl import *; from ledger import rec; import numpy as np, heapq
P=read('arki0021'); n=P.n; F=float; assert P.obj[1]==('n','-1000.0') and P.sense=='min' and not any(P.g.values()); c=np.zeros(n);k=np.zeros(n);D=[]; co=lambda t:F(t[1]) if t[0]=='n' else -F(t[1][1])
for t in P.obj[2][1:]:
    if t[0]!='*': raise ValueError(t)
    w=co(t[1]); a=t[2][1]; assert t[2][0]=='log' and a[0]=='+'
    if a[1][0]=='/': 
        num,den=a[1][1:]; assert num[0]=='*' and num[1][0]=='*' and num[1][1]==('n','0.77') and num[2]==('+',('n','3115.6025'),('v',0)) and den[0]=='+' and den[2]==num[1][2] and a[2]==('neg',('v',0)) and a[3]==('n','100.0') and len(a)==4; j=num[1][2][1]; assert c[j]==0; c[j]=w; k[j]=F(den[1][1])
    else: assert a[1][0]=='n' and a[2][0]=='*' and a[2][2]==('v',0) and len(a)==3; D.append((w,F(a[1][1]),-co(a[2][1])))
D=np.array(D); J=np.arange(1,n); assert (c[1:]>0).all() and (k[1:]>0).all() and (D>0).all(); c,k=c[1:],k[1:]; row=[r for r in range(P.m) if len(P.J[r])>1]; assert len(row)==1 and P.cl[row[0]]==P.cu[row[0]]==0 and P.J[row[0]][0]==1 and all(P.J[row[0]][j]==-1 for j in J) and P.cu[1-row[0]]==100
lo=5e-5; assert (P.lb[1:]==lo).all() if isinstance(P.lb,np.ndarray) else all(v==lo for v in P.lb[1:]); X=[solx(P,q) for q in readsol('arki0021').values()]; x0=min(X,key=lambda x:objective(P,x)); print('listed',objective(P,x0),violation(P,x0),'u',x0[0],'e/g min',(D[:,1]/D[:,2]).min())
def xs(al,be,l):                              # argmax_x>=lo c log(al x/(k+x)+be)-l x : (k+x)((al+be)x+be k)=al k c/l
    A=al+be;B=(al+2*be)*k;C=be*k*k-al*k*c/l; return np.maximum(lo,(-B+np.sqrt(np.maximum(B*B-4*A*C,0)))/(2*A))
def ub(u0,u1,l):
    al,be=.77*(3115.6025+u1),100-u0; x=xs(al,be,l); g=c*al*k/((k+x)*(al*x+be*(k+x)))-l; f=c*np.log(al*x/(k+x)+be)-l*x+np.where(x>lo,abs(g)*110,np.maximum(g,0)*110)   # concave in x, |x|<=110: tangent bound covers rounding of the stationary point
    return f.sum()*(1+0)+max(l*u0,l*u1)+(D[:,0]*np.log(D[:,1]-D[:,2]*u0)).sum()+1e-11
def lam(u):                                   # multiplier with sum x = u
    a,b=1e-12,1e3; al,be=.77*(3115.6025+u),100-u
    for _ in range(200):
        m=(a*b)**.5
        if xs(al,be,m).sum()>u: a=m
        else: b=m
    return b
val=lambda u:(lambda l,al,be:(lambda x:((c*np.log(al*x/(k+x)+be)).sum()+(D[:,0]*np.log(D[:,1]-D[:,2]*u)).sum(),x))(xs(al,be,l)))(lam(u),.77*(3115.6025+u),100-u)
us=np.linspace(lo*(n-1)*1.001,99.9999,400); v=[val(u)[0] for u in us]; i=int(np.argmax(v)); a,b=us[max(i-1,0)],us[min(i+1,399)]
for _ in range(80): m1,m2=a+.382*(b-a),a+.618*(b-a); a,b=(a,m2) if val(m1)[0]>val(m2)[0] else (m1,b)
u=(a+b)/2; V,x=val(u); y=np.concatenate([[x.sum()],x]); print('best u',u,'value',-1000*V,'model',objective(P,y),violation(P,y))
bst=max(V,-objective(P,x0)/1000); tg=bst+1e-6*abs(bst); H=[(lo*(n-1),100.)]; cnt=0; w=bst
while H:
    u0,u1=H.pop(); q=ub(u0,u1,lam(min(max((u0+u1)/2,lo*(n-1)*1.0000001),100-1e-9))); cnt+=1
    if q<=tg: w=max(w,q); continue
    assert u1-u0>1e-9; m=(u0+u1)/2; H+=[(u0,m),(m,u1)]
print('intervals',cnt,'bound',-1000*w); xb=y if objective(P,y)<objective(P,x0) and violation(P,y)<1e-12 else np.array(x0)
r=rec('arki0021',-1000*w-1e-7,'rigorous','one coupling variable: for fixed total mass the problem is separable convex; branching on the total with a Lagrangian bound per interval (%d intervals)'%cnt,x=list(xb)); print({q:r[q] for q in('listed_dual','new_dual','listed_primal','new_primal','viol','relgap','closed')})
EOF
perl -e 'alarm 100; exec @ARGV' .venv/bin/python arki21.py 2>&1 | tail -7 | cut -c1-300
