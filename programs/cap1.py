"""cap1.py name copy on,.. rounds workers seconds [all] : keep only the rows of ONE network copy (a relaxation: rows and variables are dropped, cost and installation rows stay), then range tightening on it"""
import sys,copy as cp; import capsdp; from capsdp import *; import captight; from captight import *
_read=capsdp.read; COPY=None
def vset(P,e,s):
    if e[0]=='v': s.add(e[1]) if e[1]<P.n else vset(P,P.ce[e[1]-P.n],s)
    elif e[0]!='n': [vset(P,a,s) for a in e[1:] if isinstance(a,tuple)]
    return s
def expand(P,e,mp):
    if e[0]=='v': return ('v',mp[e[1]]) if e[1]<P.n else expand(P,P.ce[e[1]-P.n],mp)
    if e[0]=='n': return e
    return (e[0],)+tuple(expand(P,a,mp) if isinstance(a,tuple) else a for a in e[1:])
def reduced(nm,*a):
    capsdp.read=_read; m=M(nm); capsdp.read=reduced; P=m.P; nz=lambda k:{j for j,c in P.J[k].items() if c}; RV=[(vset(P,P.con[k],set()) if P.con[k] else set())|nz(k) for k in range(P.m)]; vb={v:b for b,B in enumerate(m.blocks) for v in B}; use={}
    for k in range(P.m):
        q={vb[j] for j in RV[k] if j in vb}
        for j in RV[k]: use.setdefault(j,set()).update(q)
    link0={j for j in use if not use[j]}-set(P.int)-{j for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}
    for _ in range(8):              # variables without a voltage row (apparent powers, totals): simultaneous propagation of the copies their rows lead to
        new={j:set() for j in link0}
        for k in range(P.m):
            for j in RV[k]&link0: new[j]|=set().union(*[use[i] for i in RV[k] if i!=j and len(use[i])==1])
        ch=False
        for j in link0:
            if not new[j]<=use[j]: use[j]=use[j]|new[j]; ch=True
        if not ch: break
    share={j for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}|set(P.int)|{j for j,b in use.items() if len(b)>1}; keep=sorted(share|{j for j,b in use.items() if b=={COPY}}); ks=set(keep); R=[k for k in range(P.m) if RV[k] and RV[k]<=ks]; mp={j:i for i,j in enumerate(keep)}
    Q=cp.copy(P); Q.n=len(keep); Q.m=len(R); Q.ce=[]; Q.lb=[P.lb[j] for j in keep]; Q.ub=[P.ub[j] for j in keep]; Q.vn=[P.vn[j] for j in keep]; Q.int=[mp[j] for j in P.int]; Q.con=[expand(P,P.con[k],mp) if P.con[k] else P.con[k] for k in R]; Q.J=[{mp[j]:c for j,c in P.J[k].items() if c} for k in R]; Q.cl=[P.cl[k] for k in R]; Q.cu=[P.cu[k] for k in R]; Q.g={mp[j]:c for j,c in (P.g.items() if isinstance(P.g,dict) else enumerate(P.g)) if c}; Q.obj=expand(P,P.obj,mp) if P.obj else P.obj; Q.keep=keep; Q.rows=R; return Q
def linsoc(s):
    """cz*z-rh = sqrt(P^2+Q^2+e^2) with Q = t*P (model row) and P<=0 or P>=0 (model bound): then sqrt(..) <= |P|*sqrt(1+t^2)+e is linear; added as an exact extra row"""
    n=0
    for z,cz,rh,sq,e in s.soc:
        if len(sq)!=2: continue
        a,b=sq
        for r,h in zip(s.E,s.Eb):
            if set(r)=={a,b} and h==0:
                t=-r[a]/r[b]; lo,hi=s.P.lb[s.y[a]],s.P.ub[s.y[a]]
                if hi<=0 or lo>=0: k=math.sqrt(1+t*t)*(1+1e-12); s.G.append({z:cz,a:k if hi<=0 else -k}); s.Gb.append(e+rh+1e-12); n+=1
                break
    s.build(); return n
def sharpen(s):
    """a=|P|sqrt(1+t^2) >= cz*z-rh-e >= m>0  =>  cz*z-rh = sqrt(a^2+e^2) <= a+e^2/(2m): replaces the loose +e; m comes from the unsharpened rows and the proved sizes s.box"""
    c=s.c.copy(); add=[]
    for z,cz,rh,sq,e in s.soc:
        if len(sq)!=2: continue
        for r,h in zip(s.G,s.Gb):
            if set(r)=={z,sq[0]} and abs(h-(e+rh+1e-12))<1e-15:
                s.c=np.zeros(s.n); s.c[z]=cz*SC; m=s.solve()[0]/SC-rh-e-1e-12
                if m>1e-3: add.append((dict(r),e*e/(2*m)+rh+1e-12))
                break
    s.c=c; s.G+=[r for r,_ in add]; s.Gb+=[h for _,h in add]; s.nsharp=len(add); s.build()
def loose(nm,c): global COPY; COPY=c; capsdp.read=reduced; s=T(nm); s.nlin=linsoc(s) if s.soc else 0; return s
def make(nm,c):
    """relaxation of one copy; proved sizes (sizes.py, from the loose model) are used when they exist, and only then are the square-root rows sharpened"""
    s=loose(nm,c); f='runs/box_%s_%d.npy'%(nm,c)
    if __import__('os').path.exists(f): s.box=np.load(f); assert len(s.box)==s.n; (sharpen(s) if s.soc else None)
    return s
def full(nm): P=_read(nm); X=np.array(min([solx(P,z) for z in readsol(nm).values()],key=lambda x:objective(P,x)),float); return P,X,objective(P,X)
def lines(s):
    idx={}
    for bl,B in enumerate(s.blocks):
        for i in range(len(B)):
            for j in range(i+1,len(B)): idx[s.R(bl,i,j)]=(bl,i,j); idx[s.I(bl,i,j)]=(bl,i,j)
    return [sorted({idx[k][1:] for q in s.E for k in q if k in idx and idx[k][0]==bl}) for bl in range(len(s.blocks))]
if __name__=='__main__':
    nm,c,on,rd,NW,TL=sys.argv[1],int(sys.argv[2]),set(sys.argv[3].split(',')),int(sys.argv[4]),int(sys.argv[5]),float(sys.argv[6]); P,X,UB=full(nm); s=make(nm,c); s.setup(on); x=X[s.P.keep]; print(nm,'copy',c,'reduced n',s.P.n,'m',s.P.m,'blocks',[len(b) for b in s.blocks],'listed point violation',violation(s.P,x),'cost',objective(s.P,x),'UB',UB); t=time.time(); v,_,st=s.solve(s.fix); print('plain relaxation %.4f'%v,st,'residual %.1e'%s.res,'%.3fs'%(time.time()-t),flush=True)
    print('RESULT',tighten(s,UB*(1+1e-7),rd,NW,TL,UB*(1-9e-5),edges=None if len(sys.argv)>7 else lines(s)))
