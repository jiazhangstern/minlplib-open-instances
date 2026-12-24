"""soundness: true feasible columns (python closure solved for r, separate code) must never be excluded; whole-model residuals of rebuilt points are checked against the original rows"""
import re,subprocess,time; exec(open('feed.py').read().split("if __name__=='__main__':")[0]); HF=-float(P.J[55][P.vn.index('x63')]); rng=np.random.default_rng(1); t0=time.time()
def column(D,e,r,f):
    B=100-D; w=(70-D*e)/B; q=(1+r)*hV(7,Tdew(7,e),e)-r*hL(8,Tbub(8,e),e); y=e; Y=[0]*8; Y[7]=y; XX=[0]*9; T=[0]*9; Lq=[0]*9; T[8]=Tbub(8,e); XX[8]=e; Lq[8]=r*D
    for n in range(6,-1,-1):
        t=Tdew(n+1,y); x=y/K(n+1,0,t); h=hL(n+1,t,x); T[n+1]=t; XX[n+1]=x; E_,Q=(e,q) if n>=f else (w,-(D*q-100*HF)/B); G=lambda y:(E_-x)*hV(n,Tdew(n,y),y)-(E_-y)*h-Q*(y-x); y=brentq(G,0,1,xtol=1e-15); Y[n]=y; Lq[n+1]=(D*(e-y)/(y-x) if n>=f else B*(y-w)/(y-x))
    T[0]=Tdew(0,y); XX[0]=y/K(0,0,T[0]); Lq[0]=B; return XX[0]-w,Y,XX,T,Lq
good={f:[] for f in range(1,8)}; bestf={}; resid=0
while time.time()-t0<40:
    f=int(rng.integers(1,8)); D=rng.uniform(50,72); e=rng.uniform(.95,min(1,69.9/D)) if rng.random()<.6 else .95
    try: rs=np.linspace(.1,.95,12); cs=[]
    except Exception: continue
    for r in rs:
        try: cs.append(column(D,e,r,f)[0])
        except Exception: cs.append(np.nan)
    for i in range(11):
        if cs[i]*cs[i+1]<0:
            r=brentq(lambda r:column(D,e,r,f)[0],rs[i],rs[i+1],xtol=1e-14); c,Y,XX,T,L=column(D,e,r,f); good[f].append((D,e,r)); bestf[f]=min(bestf.get(f,1e9),50*r-D)
            v=X.copy(); ix=P.vn.index
            for n in range(9): v[2*n],v[2*n+1]=XX[n],1-XX[n]; v[53+n]=T[n]
            y9=K(8,0,T[8])*e
            for n in range(9): y=Y[n] if n<8 else y9; v[18+2*n],v[19+2*n]=y,1-y; v[ix('x%d'%(73+n))]=hL(n,T[n],XX[n]); v[ix('x%d'%(82+n))]=hV(n,T[n],y)
            for n in range(9): v[36+n]=L[n]
            for n in range(8): v[45+n]=L[n+1]-(100-D) if n<f else L[n+1]+D
            v[ix('x70')],v[ix('x71')],v[ix('x72')]=r,D,100-D
            for k in range(7): v[ix('x%d'%(63+k))]=100.*(k+1==f); v[ix('b%d'%(91+k))]=float(k+1==f)
            resid=max(resid,max(max(P.cl[k]-activity(P,k,v),activity(P,k,v)-P.cu[k])/(1+(100 if k in range(18,36) or 55<=k<=61 else 0)) for k in range(P.m)))
print('feasible columns',{f:len(g) for f,g in good.items()},'best sampled cost by feed tray',{f:round(b,3) for f,b in sorted(bestf.items())},'largest residual in original rows (relative) %.1e'%resid)
bad=tot=0
for f,g in good.items():
    if not g: continue
    L=[]
    for D,e,r in g:
        for w in (1e-6,1e-3,.03,.2):
            a=rng.random(3); W=np.array([30,.05,.85])*w; p=np.array([D,e,r]); lo=np.maximum(p-a*W,[50,.95,.1]); hi=np.minimum(p+(1-a)*W,[80,1,.95]); L.append(' '.join(repr(float(z)) for z in np.r_[lo,hi]))
    o=subprocess.run(['./feed_bb',str(f),'0','0','c'],input='\n'.join(L),capture_output=True,text=True).stdout.split('\n')
    for l in o:
        q=l.split()
        if q: tot+=1; bad+=(q[0]=='0') or (q[0]=='1' and not(float(q[1])<=1e-10 and float(q[2])>=-1e-10))
print('boxes holding a true column',tot,'wrongly excluded',bad)
