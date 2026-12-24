"""tight support values for the two-input units of chp_shorttermplan2d. sup over the operating region = max(interior stationary point, border). Interior: grid points whose gradient could vanish inside the cell, value + curvature term.
Border (box edges and region curve inside the box): fine samples, value + (second difference) term, since a C2 function on an interval is <= larger end value + step^2/8*max|f''|."""
from chp2b import *
import chp2b
class Unit2(Unit):
    def __init__(s,u,t):
        Unit.__init__(s,u,t); s.two=len(s.x)==2
        if not s.two: return
        a,b=s.dim; V={a:s.IN[0],b:s.IN[1]}; s.dF=[np.array([ev(d(p,c),V)*np.ones(s.IN.shape[1]) for p in s.f]) for c in s.dim]
        s.M=[[np.array([np.abs(ev(d(d(p,c),e),V)*np.ones(s.IN.shape[1])).max()*1.05 for p in s.f]) for e in s.dim] for c in s.dim]
        r,c0=s.reg; g=lambda x,y:ev(r,{a:x,b:y})-c0; (al,au),(bl,bu)=s.box; N=12001; xs=np.linspace(al,au,N); ys=np.linspace(bl,bu,N); L=[]
        co=lambda *m:r.get(tuple(sorted(m)),0.); 
        def keep(x,y):      # runs of consecutive samples inside the region; the neighbour just outside is kept too (its value is only used as an over-estimate)
            ok=g(x,y)<=1e-9*max(1,abs(c0)); ok2=ok.copy(); ok2[1:]|=ok[:-1]; ok2[:-1]|=ok[1:]; L.append((x,y,ok2))
        # box edges: cut exactly at the crossing with the region curve
        def edge(fix,val,gr):
            x,y=(np.full(N,val),gr) if fix==0 else (gr,np.full(N,val)); L_=[x,y]; o=1-fix; vv=(a,b)
            A=co(vv[o],vv[o]); B=co(vv[o])+co(a,b)*val; C=co(vv[fix],vv[fix])*val*val+co(vv[fix])*val-c0+co(); D=B*B-4*A*C; q=[]
            if D>=0: q=[(-B+z*math.sqrt(D))/(2*A) for z in (1,-1)] if abs(A)>1e-14 else [-C/B]
            t=np.sort(np.concatenate([gr,[z for z in q if gr[0]<z<gr[-1]]])); x,y=(np.full(len(t),val),t) if fix==0 else (t,np.full(len(t),val)); ok=g(x,y)<=1e-7*max(1,abs(c0)); L.append((x,y,ok))
        edge(0,al,ys); edge(0,au,ys); edge(1,bl,xs); edge(1,bu,xs)
        for o,gr,(lo,hi) in ((1,xs,(bl,bu)),(0,ys,(al,au))):          # region curve solved for the second / first input
            vo,vf=(b,a) if o==1 else (a,b); A=co(vo,vo); B=co(vo)+co(a,b)*gr; C=co(vf,vf)*gr*gr+co(vf)*gr-c0; D=B*B-4*A*C
            for z in (1,-1):
                with np.errstate(all='ignore'): w=(-B+z*np.sqrt(np.where(D>=0,D,np.nan)))/(2*A)
                ok=np.isfinite(w)&(w>=lo-1e-9)&(w<=hi+1e-9); w=np.where(ok,w,lo); L.append((gr,w,ok) if o==1 else (w,gr,ok))
        s.B=[]
        for x,y,ok in L:
            i=np.nonzero(ok)[0]
            if len(i): FF=np.array([ev(p,{a:x,b:y})*np.ones(len(x)) for p in s.f]); s.B.append((np.vstack([x,y])[:,i],FF[:,i],np.diff(i)==1))
        s.nb=sum(q[0].shape[1] for q in s.B)
    def z(s,lam,mu):
        if not s.two: return Unit.z(s,lam,mu)
        v=lam@s.F+mu@s.IN; can=np.ones(len(v),bool)
        for c in range(2): can&=np.abs(lam@s.dF[c]+mu[c])<=sum((lam@s.M[c][e])*s.h[e] for e in range(2))*1.01+1e-12
        best=float((v[can]+lam@s.cu).max()) if can.any() else -1e99
        for X_,F_,cons in s.B:
            w=lam@F_+mu@X_; e=0.
            if len(w)>3: d2=np.abs(w[2:]-2*w[1:-1]+w[:-2])[cons[1:]&cons[:-1]]; e=float(d2.max())/4 if len(d2) else 0.
            best=max(best,float(w.max())+e)
        return best+1e-9*float(np.abs(v).max())
if __name__=='__main__':
    q=Unit2(U[9],5); o=Unit(U[9],5); g=np.random.default_rng(0); print('border samples',q.nb,'grid',q.IN.shape[1]); worst=-1; ga=[]
    tr=q.true; 
    # dense random true points as a check
    a,b=q.dim; x=g.uniform(*q.box[0],2000000); y=g.uniform(*q.box[1],2000000); ok=ev(q.reg[0],{a:x,b:y})<=q.reg[1]; x,y=x[ok],y[ok]; FF=np.array([ev(p,{a:x,b:y}) for p in q.f])
    for r in range(300):
        lam=np.abs(g.standard_normal(2)); mu=-lam@np.array([[.5,0.],[.4,1.]])*(1+.3*g.standard_normal(2)); zz=q.z(lam,mu); t=float((lam@FF+mu@np.vstack([x,y])).max()); worst=max(worst,t-zz); ga.append((zz-t,o.z(lam,mu)-t))
    print('random true points above the new value by at most %.2e'%worst,'| excess new median %.1e max %.1e | old median %.1e max %.1e'%(np.median([a for a,b in ga]),max(a for a,b in ga),np.median([b for a,b in ga]),max(b for a,b in ga)))
