# recorded: shiporig
cd . && cat > ship2.py <<'EOF'
"""proof for the reduced shiporig problem  f(x3,x4,x9)=.0039 R sum_i c_i v_i,  R=(x3+x4)/x5, x5=x3+sqrt(x4^2-x9^2)>0, q=x9/2(.8x3+x4/3)>0, v_i=max of 5 pieces (see ship.py).
Domain: sqrt<=x4 gives R>=1, and v_i>=.2+a_i x4, .2+a_i x3, so f<T forces x4,x3<=XM; x3>-x4 because x5>0; 1<=x9<=x4."""
import ship as S; from ivbb import *
from ledger import rec
K,C,A=S.K,S.C,S.A; ub=objective(S.P,S.sol); T=ub*(1-3e-5); XM=(T/.0039-.2*C.sum())/(C@A)*(1+1e-9); print('ub',ub,'viol %.1e'%violation(S.P,S.sol),'domain bound',XM)
def ev_(l,h,grad):
    N=len(l); X=[]
    for i in range(3): g=np.zeros((3,N)); g[i]=1; X.append(V(l[:,i],h[:,i],g if grad else None,g.copy() if grad else None))
    k=lambda v:V(np.full(N,v),np.full(N,v)); x3,x4,x9=X; r=fsqrt(mul(add(x4,neg(x9)),add(x4,x9))); x5=add(x3,r); num=add(x3,x4); q=mul(scal(.5,x9),add(scal(.8,x3),scal(.333333333333333,x4))); return k,x3,x4,x9,x5,num,q
def pieces(k,x3,x4,x9,x5,q,i):
    iq=recip(q); u=scal(K[i],x5); lu=flog(u); return [k(1.05),add(k(.2),scal(A[i],x3)),add(k(.2),scal(A[i],x4)),mul(u,iq),mul(scal(4.4,fexp(scal(1.33333333333333,lu))),mul(recip(x9),iq))]
def pick(G,s):
    d=G[1].gl is not None or any(g.gl is not None for g in G); z=lambda g,a:getattr(g,a) if getattr(g,a) is not None else 0*[q for q in G if q.gl is not None][0].gl
    return V(np.choose(s,[g.l for g in G]),np.choose(s,[g.h for g in G]),np.choose(s,[z(g,'gl') for g in G]) if d else None,np.choose(s,[z(g,'gh') for g in G]) if d else None)
def bound(l,h):
    with np.errstate(all='ignore'):
        k,x3,x4,x9,x5,num,q=ev_(l,h,True); dead=(x5.h<=0)|(q.h<=0)|(num.h<=0)|(x4.h<x9.l)
        nx=np.maximum(num.l,0); R=np.maximum(dn(nx/np.where(x5.h>0,x5.h,1)),1.); s=np.zeros(len(l)); xl=np.maximum(x5.l,0); qh=np.where(q.h>0,q.h,1)
        for i in range(3):
            v=np.maximum.reduce([np.full(len(l),1.05),dn(.2+dn(A[i]*x3.l)),dn(.2+dn(A[i]*x4.l)),dn(dn(K[i]*xl)/qh),dn2(dn2(4.4*(dn(K[i]*xl)**1.33333333333333)/up(x9.h*qh)))]); s=dn(s+dn(C[i]*v))
        nat=dn(dn(.0039*R)*s); c=(l+h)/2; rad=up(np.maximum(h-c,c-l)).T
        g_=ev_(c,c,False); m=np.full(len(l),-INFV); good=(x5.l>0)&(q.l>0)&(x4.l>x9.h)
        if good.any():
            kk,a3,a4,a9,a5,an,aq=g_; Rb=mul(num,recip(x5)); Rc=mul(an,recip(a5)); sb=sc=None
            for i in range(3):
                pc=pieces(kk,a3,a4,a9,a5,aq,i); s_=np.argmax(np.nan_to_num(np.stack([p.l for p in pc]),nan=-1e300),0); pb=pieces(k,x3,x4,x9,x5,q,i); vb,vc=scal(C[i],pick(pb,s_)),scal(C[i],pick(pc,s_)); sb=vb if sb is None else add(sb,vb); sc=vc if sc is None else add(sc,vc)
            fb=scal(.0039,mul(Rb,sb)); fc=scal(.0039,mul(Rc,sc)); d=up((np.maximum(np.abs(fb.gl),np.abs(fb.gh))*rad).sum(0)*(1+1e-13)); m=np.where(good&np.isfinite(d),dn(fc.l-d),-INFV)
        return np.maximum(nat,np.nan_to_num(m,nan=-INFV,neginf=-INFV)),dead
if __name__=='__main__':
    rng=np.random.default_rng(0); bad=0                       # test: bound below the true value at random interior points
    for w in (30,3,.1,1e-3):
        c=np.stack([rng.uniform(-20,76,2000),*np.sort(rng.uniform(1,76,(2,2000)),0)[::-1]],1); l=c-w*rng.random((2000,3)); h=c+w*rng.random((2000,3)); l[:,1:]=np.maximum(l[:,1:],1); b,dead=bound(l,h)
        for i in range(2000):
            x=l[i]+(h[i]-l[i])*rng.random(3)
            if x[1]<x[2] or x[0]+math.sqrt(x[1]**2-x[2]**2)<=0 or .8*x[0]+x[1]/3<=0: continue
            bad+=dead[i] or b[i]>S.F(*x)[0]*(1+1e-12)
    print('soundness violations',bad); L=[(np.array([[-XM,1.,1.]]),np.array([[XM,XM,XM]]))]; n=0; t0=time.time()
    while L and time.time()-t0<80:
        l,h=L.pop()
        if len(l)>20000: L.append((l[20000:],h[20000:])); l,h=l[:20000],h[:20000]
        n+=len(l); b,dead=bound(l,h); k=~(dead|(b>=T)); l,h=l[k],h[k]
        if len(l): i=(h-l).argmax(1); r=np.arange(len(l)); m=(l[r,i]+h[r,i])/2; h1=h.copy();h1[r,i]=m; l2=l.copy();l2[r,i]=m; L.append((np.concatenate([l,l2]),np.concatenate([h1,h])))
    print('boxes',n,'done',not L,'%.0fs'%(time.time()-t0),'' if not L else (sum(len(a) for a,_ in L),L[-1][0][0],L[-1][1][0]))
    if not L and not bad: r=rec('shiporig',T,'rigorous','x0-x2 eliminated by monotonicity, then interval branch and bound in 3 variables, %d boxes'%n); print({k:r[k] for k in ('listed_dual','new_dual','listed_primal','relgap','closed')})
EOF
sed -i '' "s/^sol=solx.*$/&/; s/^f=lambda u/if __name__!='__main__': rng=None\nf=lambda u/" ship.py && .venv/bin/python - <<'EOF'
s=open('./ship.py').read()
i=s.index("rng=np.random.default_rng(0); best="); s=s[:i]+"if __name__=='__main__':\n    "+s[i:].replace("\nprint('bounds'","\n    print('bounds'"); open('./ship.py','w').write(s)
EOF
PYTHONWARNINGS=ignore perl -e 'alarm 110; exec @ARGV' .venv/bin/python ship2.py 2>&1 | tail -6 | cut -c1-300
