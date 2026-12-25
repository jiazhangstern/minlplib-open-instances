"""slack 1 - lhs/rhs of the three-point inequality at many triples on the graphics processor (single precision, error about 1e-6..1e-5): only for finding candidates, which are then evaluated in double precision (tp3b.Ev)"""
import os; os.environ['MLX_ENABLE_TF32']='0'
import numpy as np, mlx.core as mx
class GEv:
    def __init__(s,md,x):
        s.md=md; s.x=x; F=md.full(x) if hasattr(md,'full') else md.mats(x); s.F=[mx.array(f.astype(np.float32)) for f in F]; s.one=mx.array((F[0]@md.one).astype(np.float32)); s.a=x[:md.dL+1].astype(np.float32)
    def leg(s,k,u,sn,pk):
        d=s.md.d3; out=[pk]
        if d>k: out.append(u*float(np.sqrt(2*k+3))*pk)
        for l in range(k+2,d+1): a=float(np.sqrt((4*l*l-1)/(l*l-k*k))); b=float(np.sqrt(((l-1)**2-k*k)/(4*(l-1)**2-1))); out.append(a*(u*out[-1]-b*out[-2]))
        return mx.stack(out,1)
    def block(s,P):         # P = (side a, side b, angle) in radians, double
        md=s.md; a,b,ph=P.T; w=np.clip(np.cos(a)*np.cos(b)+np.sin(a)*np.sin(b)*np.cos(ph),-1,1); U=[np.cos(a),np.cos(b),w]; Sn=[np.sin(a),np.sin(b),np.sqrt(np.maximum(0,1-w*w))]; A=[]
        for i,j,l in ((0,1,2),(0,2,1),(1,2,0)): A.append(np.arccos(np.clip((U[l]-U[i]*U[j])/np.maximum(Sn[i]*Sn[j],1e-150),-1,1)))
        r=sum(1/np.sqrt(np.maximum(2-2*u,1e-300)) for u in U); r=mx.array(r.astype(np.float32)); Al=[mx.array(q.astype(np.float32)) for q in A]; u=mx.array(np.concatenate(U).astype(np.float32)); sn=mx.array(np.concatenate(Sn).astype(np.float32)); M=len(P)
        p0,p1=mx.ones_like(u),u; h=float(s.a[0])*p0+float(s.a[1])*p1
        for l in range(2,md.dL+1): p0,p1=p1,((2*l-1)*u*p1-(l-1)*p0)/l; h=h+float(s.a[l])*p1
        t=0.; pk=mx.ones_like(u)*float(np.sqrt(.5))
        for k,F in enumerate(s.F):
            if k: pk=pk*sn*float(np.sqrt((2*k+1)/(2*k)))
            L=s.leg(k,u,sn,pk); LF=L@F; h=h+(LF*L).sum(1)/(3*(md.N-2))
            if k==0: h=h+2*(L@s.one)/(3*(md.N-2))
            for q,(i,j) in enumerate(((0,1),(0,2),(1,2))): t=t+mx.cos(k*Al[q])*(LF[i*M:(i+1)*M]*L[j*M:(j+1)*M]).sum(1)/3
            if k%8==7: mx.eval(h,t,pk)
        if getattr(md,'nf',0):          # force balance terms, in double precision on the processor (cheap)
            from tp3g import P0
            c=s.x[md.dL+1:md.dL+1+md.nf]; q=[np.polynomial.legendre.legval(z,c) for z in U]; D=[np.maximum(2-2*z,1e-300)**-1.5 for z in U]; e=0.
            for i,j,l in ((0,1,2),(0,2,1),(1,2,0)): e=e+(U[l]-U[i]*U[j])*(q[j]*D[i]+q[i]*D[j])
            for z,y,d in zip(U,q,D): e=e+2/(md.N-2)*(1-z*z)*d*y
            t=t+mx.array(e.astype(np.float32))
        o=1-(h[:M]+h[M:2*M]+h[2*M:]+t)/r; mx.eval(o); return np.array(o)
    def __call__(s,P,B=60000): o=np.concatenate([s.block(P[i:i+B]) for i in range(0,len(P),B)]); mx.clear_cache(); return o
if __name__=='__main__':
    import sys,time; sys.path[:0]=['work','.']; import tp3b as T
    md=T.Md(200,95,38); X=np.load('work/tp3b_200_95_38_all_r5.npz')['X']
    P=T.samp(1.1,.5,3); g=np.random.default_rng(0); Q=P[g.permutation(len(P))[:20000]]; 
    for x in X[[0,-1]]:
        t=time.time(); G=GEv(md,x); v=G(P); t1=time.time()-t; t=time.time(); e=T.slack(T.Ev(md,x),Q); w=G(Q); print('%d points %.1fs gpu; 20000 points cpu %.1fs; largest difference %.1e, at slack<1e-3 %.1e'%(len(P),t1,time.time()-t,abs(e-w).max(),abs(e-w)[e<1e-3].max()),flush=True)
