from sam import *
def terms():
    D={}; const=0.
    for e in P.obj[1:]:
        if e[0]=='n': const+=float(e[1]); continue
        assert e[0]=='*',e; f,v=(e[1],e[2]) if e[2][0]=='v' else (e[2],e[1]); j=v[1]; y=np.zeros(P.n); y[j]=.3; D[j]=D.get(j,0.)+float(ev(f,y,P))-math.log(.3+1e-4); y[j]=.7; assert abs(ev(f,y,P)-math.log(.7001)-D[j])<1e-9
    return D,const
D,const=terms(); J=np.array(sorted(D)); C=np.array([D[j] for j in J]); EPS=1e-4
def obj(x):
    x=np.asarray(x,float); return float((x[J]*(np.log(x[J]+EPS)+C)).sum()+const)
def relax(lo,hi,solve='CLARABEL',extra=None):
    x=cp.Variable(n); u=x[J]+EPS; f=cp.sum(-cp.entr(u))-EPS*cp.sum(cp.log(u))+C@x[J]+const
    a,y,t=x[A],x[S]+K,x[T]; al,au=lo[A],hi[A]; yl,yu=lo[S]+K,hi[S]+K
    con=[M@x==rl,x>=lo,x<=hi, t>=cp.multiply(yl,a)+cp.multiply(al,y)-al*yl, t>=cp.multiply(yu,a)+cp.multiply(au,y)-au*yu, t<=cp.multiply(yu,a)+cp.multiply(al,y)-al*yu, t<=cp.multiply(yl,a)+cp.multiply(au,y)-au*yl]
    p=cp.Problem(cp.Minimize(f),con); v=p.solve(solver=solve); return p.status,v,x.value,con
if __name__=='__main__':
    print('objective check',obj(X),objective(P,X)); t=time.time(); X=np.array(X); assert (X>=lb-1e-6).all() and (X<=ub+1e-6).all(),(np.max(lb-X),np.max(X-ub))
    st,v,x,con=relax(lb,ub); print(st,'relaxation value',v,'listed',obj(X),'%.0fs'%(time.time()-t)); r=np.abs(x[T]-x[A]*(x[S]+K)); print('product errors sum %.4f max %.4f'%(r.sum(),r.max())); np.save('runs/op/sam_x.npy',x)
    e=np.array([abs(x[j]-X[j]) for j in sorted(set(S))]); print('largest differences of totals',np.sort(-e)[:8]*-1)
