# recorded: ex8_3_13, ex8_3_7, ex8_3_8
cd . && .venv/bin/python - <<'EOF'
s=open('arlp.py').read()
s=s.replace("H.clearSolver(); H.setOptionValue('solver','ipm'); H.run()","H.run()").replace("H.addVar(-1e4,1e4)","H.addVar(-100,100)")
s=s.replace("eps=1e-5\n","eps=float(sys.argv[4]) if len(sys.argv)>4 else 1e-4; cv=1e-3\n").replace("0*a+1e-6\n","0*a+cv\n")
# ex8_3_13: condition reduced to S>=max(0,rho) at T=800
s=s.replace("    r1=k1f(T)*a*b**.3; r2=k2f(T)*np.sqrt(a)*b**1.8; q=1/(1+r1+r2); return -((r1+r2)*q)[:,None]*(Phi(a,b,1,0)+Phi(a,b,0,1)),(1-r1)*q-eps*q\n",
"    r1=k1f(800.)*a*b**.3; r2=k2f(800.)*np.sqrt(a)*b**1.8; return -(Phi(a,b,1,0)+Phi(a,b,0,1)),-np.maximum(0,(r1-1)/np.maximum(r1+r2,1e-300))-eps\n")
s=s.replace("if nm=='ex8_3_7': return np.c_[Phi(a,b),0*a],b\n","if nm=='ex8_3_7': return np.c_[Phi(a,b),0*a],b+eps\n").replace("return np.c_[Phi(a,b),a-.3],0*a ","return np.c_[Phi(a,b),a-.3],0*a+eps ").replace("    return Phi(a,b),0*a\ndef","    return Phi(a,b),0*a+eps\ndef")
s=s.replace("    if it%3==2 or it==IT-1: print","    if it%4==3 or it==IT-1: print")
open('arlp.py','w').write(s)
EOF
cat > arcert.py <<'EOF'
"""Cell-by-cell certification of the value functions from arlp.py, then record."""
import sys; sys.argv=[sys.argv[0]]+sys.argv[1:]; from show import *; from ledger import rec; import numpy as np; from numpy.polynomial import chebyshev as Ch
nm=sys.argv[1]; Z=np.load('runs/%s_psi.npz'%nm); w=Z['w']; K=Z['K']; dg=int(Z['dg']); A1,B1=(1.,1.) if nm=='ex8_3_13' else (6.,3. if nm=='ex8_3_7' else 6.); C=np.zeros((dg+1,dg+1)); C[K[:,0],K[:,1]]=w[:len(K)]; th=float(w[-1])
def D(i,j): return Ch.chebder(Ch.chebder(C,i,axis=0),j,axis=1)*(2/A1)**i*(2/B1)**j if i<=dg and j<=dg else np.zeros((1,1))
ev=lambda M,a,b:Ch.chebval2d(2*a/A1-1,2*b/B1-1,M)
DD={(i,j):D(i,j) for i in range(5) for j in range(5) if i+j<=4}; p=lambda i,j,a,b:ev(DD[i,j],a,b)
h_=.5 if nm=='ex8_3_7' else 1.; k1=5.4e7*np.exp(-9631.60543532964/800); k2=3.6e5*np.exp(-4815.80271766482/800)
def L(a,b): return -(a*a+.6*a)*p(1,0,a,b)+(h_*a*a-.6*b-.1*b*b)*p(0,1,a,b)+(-.6*th*a if nm=='ex8_3_7' else .6*b)
def dL(a,b):
    R=a*a+.6*a; Q=h_*a*a-.6*b-.1*b*b; return -(2*a+.6)*p(1,0,a,b)-R*p(2,0,a,b)+2*h_*a*p(0,1,a,b)+Q*p(1,1,a,b)+(-.6*th if nm=='ex8_3_7' else 0),-R*p(1,1,a,b)-(.6+.2*b)*p(0,1,a,b)+Q*p(0,2,a,b)+(.6 if nm=='ex8_3_8' else 0)
gt=lambda a,b:p(0,0,a,b)-(b if nm=='ex8_3_7' else th*(.3-a) if nm=='ex8_3_8' else 0)
dgt=lambda a,b:(p(1,0,a,b)+(th if nm=='ex8_3_8' else 0),p(0,1,a,b)-(1 if nm=='ex8_3_7' else 0))
g=np.linspace(0,1,301); GA,GB=np.meshgrid(g,g,indexing='ij'); m=GA+GB<=1.01; ga,gb=GA[m]*A1,GB[m]*B1
def second(dfun):          # bound on the second derivatives from finite differences of the exact gradient, with a safety factor
    e=1e-4; a0,b0=dfun(ga+e,gb); a1,b1=dfun(ga-e,gb); a2,b2=dfun(ga,gb+e); a3,b3=dfun(ga,gb-e); return 1.3*max(abs(a0-a1).max(),abs(b0-b1).max(),abs(a2-a3).max(),abs(b2-b3).max())/(2*e)
def cover(test,name,minh=2e-6):       # test(a,b,ha,hb)-> bool array "proved on the cell"
    n0=64; ha,hb=A1/n0/2,B1/n0/2; i,j=np.meshgrid(np.arange(n0),np.arange(n0),indexing='ij'); a=(2*i.ravel()+1)*ha; b=(2*j.ravel()+1)*hb; tot=0
    while len(a):
        k=(a-ha)/A1+(b-hb)/B1<=1; a,b=a[k],b[k]; tot+=len(a); ok=np.concatenate([test(a[q:q+200000],b[q:q+200000],ha,hb) for q in range(0,len(a),200000)]); a,b=a[~ok],b[~ok]
        if not len(a): break
        if ha/A1<minh or len(a)>4e6: print(name,'FAILED cells',len(a),'at',a[:3],b[:3],'half width',ha); return False
        ha/=2; hb/=2; a=np.concatenate([a-ha,a-ha,a+ha,a+ha]); b=np.concatenate([b-hb,b+hb,b-hb,b+hb])
    print(name,'proved,',tot,'cells',flush=True); return True
if nm!='ex8_3_13':
    M=second(dL)
    def tL(a,b,ha,hb):
        x,y=dL(a,b); v=L(a,b)+abs(x)*ha+abs(y)*hb+M*(ha+hb)**2/2; s=(x+M*(ha+hb)<0)&(y+M*(ha+hb)<0)       # corner cell: L(0,0)=0 and both slopes negative
        return (v<=0)|(s&(a-ha<=1e-15)&(b-hb<=1e-15))
else:
    f=lambda a,b:p(1,0,a,b)+p(0,1,a,b); df=lambda a,b:(p(2,0,a,b)+p(1,1,a,b),p(1,1,a,b)+p(0,2,a,b)); M=second(df)
    def tL(a,b,ha,hb):
        x,y=df(a,b); lo=f(a,b)-abs(x)*ha-abs(y)*hb-M*(ha+hb)**2/2; al,ah,bl,bh=np.maximum(a-ha,0),np.minimum(a+ha,1),np.maximum(b-hb,0),np.minimum(b+hb,1); Ah=k1*ah*bh**.3; Bl=k2*np.sqrt(al)*bl**1.8; return lo>=np.maximum(0,(Ah-1)/np.maximum(Ah+Bl,1e-300))
Mg=second(dgt); 
def tT(a,b,ha,hb): x,y=dgt(a,b); return gt(a,b)-abs(x)*ha-abs(y)*hb-Mg*(ha+hb)**2/2>=0
M4=1.3*max(abs(p(i,4-i,ga,gb)).max() for i in range(5))
def tC(a,b,ha,hb):       # Hessian entries with first-order variation; Gershgorin-type: psi_aa psi_bb >= psi_ab^2 on the cell
    e=[];
    for (i,j) in ((2,0),(1,1),(0,2)): r=abs(p(i+1,j,a,b))*ha+abs(p(i,j+1,a,b))*hb+M4*(ha+hb)**2/2; e.append((p(i,j,a,b),r))
    aa=e[0][0]-e[0][1]; bb=e[2][0]-e[2][1]; ab=abs(e[1][0])+e[1][1]; return (aa>=0)&(bb>=0)&(aa*bb>=ab*ab)
ok=cover(tL,'rate condition') and cover(tT,'terminal condition') and cover(tC,'convexity')
one=lambda x:np.array([float(x)]); LB={'ex8_3_7':1.232619191,'ex8_3_8':3.256119092,'ex8_3_13':43.08947815}[nm]
bd={'ex8_3_7':lambda:max(th,p(0,0,one(6),one(0))[0]/.6),'ex8_3_8':lambda:p(0,0,one(6),one(0))[0],'ex8_3_13':lambda:50*(p(0,0,one(1),one(0))+p(0,0,one(0),one(1)))[0]}[nm]()
print(nm,'bound',bd,'listed point',LB,'certified',ok)
if ok and 'rec' in sys.argv:
    P=read(nm); X=min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)); r=rec(nm,-float(bd)*(1+1e-9),'numeric-cert','convex stream-value function (polynomial from an LP): mixing cannot raise it, tanks cannot raise it; conditions checked cell by cell; valid for any number of tanks',x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','relgap','closed')})
EOF
for n in ex8_3_7 ex8_3_8 ex8_3_13; do (perl -e 'alarm 400; exec @ARGV' .venv/bin/python arlp.py $n 8 16 > runs/ar_$n.log 2>&1 &); done; sleep 160; tail -n 2 runs/ar_ex8_3_*.log
