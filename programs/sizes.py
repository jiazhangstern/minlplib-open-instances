"""sizes.py : a PROVED size limit for every lifted quantity of a capacitor relaxation (replaces the assumed BOX=10).
Step 1  every quantity k gets -(am_k t+bm_k) <= x_k <= ap_k t+bp_k, with t = sum of |v|^2 (trace of the voltage matrix), from the model bounds and rows alone.
Step 2  approximate multipliers z for max t, projected on the dual cone: t <= b.z + sum|r_k||x_k| <= b.z + mu + kappa t, so t <= (b.z+mu)/(1-kappa).
Step 3  each |v_i|^2 (and every quantity still large) is maximised the same way with the residual charged at the proved limits."""
from cap1 import *; import cap1, capsdp
def affine(s):
    n=s.n; I=np.inf; ap,bp,am,bm=(np.full(n,I) for _ in range(4))
    for bl,B in enumerate(s.blocks):
        N=len(B)
        for i in range(N):
            k=s.R(bl,i,i); ap[k]=1.; bp[k]=0.; am[k]=0.; bm[k]=0.
            for j in range(i+1,N):
                for q in (s.R(bl,i,j),s.I(bl,i,j)): ap[q]=am[q]=.5; bp[q]=bm[q]=0.
    for j,k in ((j,s.col[j] if j in s.col else k0) for k0,j in enumerate(s.y)):
        if s.P.ub[j]<1e19: ap[k]=0.; bp[k]=max(s.P.ub[j],0.)
        if s.P.lb[j]>-1e19: am[k]=0.; bm[k]=max(-s.P.lb[j],0.)
    rows=[(r,b) for r,b in zip(s.E,s.Eb)]+[({k:-c for k,c in r.items()},-b) for r,b in zip(s.E,s.Eb)]+list(zip(s.G,s.Gb))
    for _ in range(200):                                    # row: sum c x <= b ; bound the side of x_k that c_k points to, only where nothing is known yet
        ch=False
        for r,b in rows:
            it=[(k,c) for k,c in r.items() if c]
            for k,c in it:
                if (c>0 and np.isfinite(ap[k])) or (c<0 and np.isfinite(am[k])): continue
                a_=0.; b_=b
                for q,d in it:
                    if q==k: continue
                    a_+=abs(d)*(am[q] if d>0 else ap[q]); b_+=abs(d)*(bm[q] if d>0 else bp[q])
                if np.isfinite(a_) and np.isfinite(b_):
                    if c>0: ap[k],bp[k]=a_/c,max(b_/c,0.)
                    else: am[k],bm[k]=a_/-c,max(b_/-c,0.)
                    ch=True
        for z,cz,rh,sq,e in s.soc:                          # model equality cz*z-rh = |(sq,e)| <= sum|sq|+e
            if np.isfinite(ap[z]) and np.isfinite(am[z]): continue
            a_=sum(max(ap[q],am[q]) for q in sq); b_=sum(max(bp[q],bm[q]) for q in sq)
            if np.isfinite(a_) and np.isfinite(b_): ap[z]=am[z]=a_/abs(cz); bp[z]=bm[z]=(b_+abs(e)+abs(rh))/abs(cz); ch=True
        if not ch: break
    return np.maximum(ap,am),np.maximum(bp,bm)
def project(s,z):
    """same projection as capsdp.lower, returned as a vector"""
    z=z.copy(); k=0
    for cn in s.cones:
        t=type(cn).__name__
        if t.startswith('Zero'): k+=cn.dim
        elif t.startswith('Nonneg'): z[k:k+cn.dim]=np.maximum(z[k:k+cn.dim],0); k+=cn.dim
        elif t.startswith('Second'): z[k]=max(z[k],np.linalg.norm(z[k+1:k+cn.dim])); k+=cn.dim
        else:
            n=cn.dim; L_=n*(n+1)//2; ju,iu=np.tril_indices(n); S=np.zeros((n,n)); S[iu,ju]=z[k:k+L_]; S=np.where(np.eye(n)>0,S,S/r2); S=np.triu(S)+np.triu(S,1).T; w,Q=np.linalg.eigh(S)
            if w[0]<0: S=(Q*np.maximum(w,0))@Q.T; z[k:k+L_]=np.where(iu==ju,S[iu,ju],S[iu,ju]*r2)
            k+=L_
    return z
def duals(s,c):
    out=[]
    for kw in (dict(static_regularization_constant=1e-7,equilibrate_max_iter=50),{}):
        o=clarabel.DefaultSettings(); o.verbose=False; o.max_threads=1; o.max_iter=200
        for a,v in kw.items(): setattr(o,a,v)
        q=clarabel.DefaultSolver(sp.csc_matrix((s.n,s.n)),c,s.A,s.b,s.cones,o).solve(); z=np.array(q.z)
        if np.isfinite(z).all(): out.append((str(q.status),project(s,z)))
    return out
def sizes(s,log=False,extra=True):
    al,be=affine(s); assert np.isfinite(al).all() and np.isfinite(be).all(),[s.P.vn[s.y[k]] if k<len(s.y) else k for k in range(s.n) if not np.isfinite(al[k]+be[k])][:9]
    D=[s.R(bl,i,i) for bl,B in enumerate(s.blocks) for i in range(len(B))]; c=np.zeros(s.n); c[D]=-1.; t=np.inf; info=None
    for st,z in duals(s,c):
        r=c+s.A.T@z; ka=float(abs(r)@al); mu=float(abs(r)@be); v=float(s.b@z)
        if ka<1 and (v+mu)/(1-ka)<t: t=(v+mu)/(1-ka)*(1+1e-12); info=(st,v,ka,mu)
    if not np.isfinite(t): return None,(t,info)
    box=al*t+be
    for k in D: box[k]=min(box[k],t)
    for bl,B in enumerate(s.blocks):
        for i in range(len(B)):
            v=B[i]; k=s.R(bl,i,i)
            if s.P.ub[v]<1e9: box[k]=min(box[k],max(abs(s.P.ub[v]),abs(s.P.lb[v]))**2)
    def offd():
        for bl,B in enumerate(s.blocks):
            for i in range(len(B)):
                for j in range(i+1,len(B)):
                    w=math.sqrt(box[s.R(bl,i,i)]*box[s.R(bl,j,j)])
                    for q in (s.R(bl,i,j),s.I(bl,i,j)): box[q]=min(box[q],w)
    offd(); t0=t
    if extra:
        for rep in range(2):
            for k in [k for k in range(s.n) if (k in D or k<len(s.y)) and box[k]>2.]:
                up=[]
                for sg in ((-1.,) if k in D else (-1.,1.)):
                    c=np.zeros(s.n); c[k]=sg; best=box[k]
                    for st,z in duals(s,c)[:1]: best=min(best,float(s.b@z)+float(abs(c+s.A.T@z)@box))
                    up.append(best)
                box[k]=min(box[k],max(max(up),0.)+1e-9)
            offd()
    for z,cz,rh,sq,e in s.soc: box[z]=min(box[z],(math.sqrt(sum(box[q]**2 for q in sq))+abs(e)+abs(rh))/abs(cz)*(1+1e-9))
    return box,(t0,info)
if __name__=='__main__':
    for a in sys.argv[1:]:
        nm,cs=a.split(':'); t1=time.time()
        for c in map(int,cs.split(',')):
            s=loose(nm,c); box,(t,info)=sizes(s); D=[s.R(bl,i,i) for bl,B in enumerate(s.blocks) for i in range(len(B))]
            if box is not None: np.save('runs/box_%s_%d.npy'%(nm,c),box)
            if box is None: print(nm,'copy',c,'NO limit proved',info); continue
            print(nm,'copy',c,'sum|v|^2 <= %.3f'%t,'status %s kappa %.1e mu %.1e'%(info[0],info[2],info[3]),'| largest |v|^2 %.4f'%box[D].max(),'| largest of all %.3f'%box.max(),'| above 10:',[(s.P.vn[s.y[k]] if k<len(s.y) else k,round(float(box[k]),2)) for k in np.argsort(-box)[:6] if box[k]>10],'%.0fs'%(time.time()-t1),flush=True)
