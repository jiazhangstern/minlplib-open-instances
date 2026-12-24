"""captight.py name on,on,... rounds workers seconds: one install choice fixed; shrink ranges of |v_i|^2 and pair angles under the cutoff, with reverse-cone cuts on every pair.
cuts for pair (i,j), rotated by mid angle t, half width d: Re(W e^-it) >= cos d * (under-estimator of sqrt(Wii Wjj)); |Im(W e^-it)| <= tan d * Re"""
import sys; from capsdp import *; import multiprocessing as mp
class T(M):
    def setup(s,on):
        s.fix={i:float(s.P.vn[s.y[i]] in on) for i in s.bin}; s.G0,s.Gb0=list(s.G),list(s.Gb); s.c0=s.c.copy(); s.lo=[];s.hi=[];s.am=[];s.ad=[]
        for bl,B in enumerate(s.blocks):
            N=len(B); s.lo.append(np.array([max(s.P.lb[v],0.)**2 for v in B],float)); s.hi.append(np.array([min(s.P.ub[v],3.)**2 if s.P.ub[v]<3 else (BOX if getattr(s,'box',None) is None else float(s.box[s.R(bl,i,i)])) for i,v in enumerate(B)],float)); s.am.append(np.zeros((N,N))); s.ad.append(np.full((N,N),np.pi))
    def rot(s,bl,i,j,t):   # rows for Re and Im of W_ij e^{-it}, i<j
        a,b=s.R(bl,i,j),s.I(bl,i,j); return {a:math.cos(t),b:math.sin(t)},{a:-math.sin(t),b:math.cos(t)}
    def cuts(s,UB=None):
        G,Gb=list(s.G0),list(s.Gb0); n=0
        for bl,B in enumerate(s.blocks):
            N=len(B); l,h=s.lo[bl],s.hi[bl]
            for i in range(N): a=s.R(bl,i,i); G.append({a:1.});Gb.append(h[i]); G.append({a:-1.});Gb.append(-l[i])
            for i in range(N):
                for j in range(i+1,N):
                    d=s.ad[bl][i,j]
                    if d>1.2: continue
                    re,im=s.rot(bl,i,j,s.am[bl][i,j]); td=math.tan(d)
                    for sg in(1.,-1.): G.append({k:sg*im.get(k,0)-td*re.get(k,0) for k in re});Gb.append(0.)
                    ai,aj=s.R(bl,i,i),s.R(bl,j,j); pl,pu,ql,qu=[math.sqrt(z) for z in (l[i],h[i],l[j],h[j])]; si,sj=1/(pl+pu),1/(ql+qu)   # sqrt(a) >= pl+(a-l)*si
                    for p,q in((pl,ql),(pu,qu)): # sqrt sqrt >= p*Q+q*Pp-p*q
                        c0=p*(ql-l[j]*sj)+q*(pl-l[i]*si)-p*q; cd=math.cos(d); r={k:-v for k,v in re.items()}; r[ai]=cd*q*si; r[aj]=cd*p*sj; G.append(r);Gb.append(-cd*c0); n+=1
        if UB is not None: G.append({k:s.c0[k]/SC for k in np.where(s.c0)[0]});Gb.append(UB/SC)
        s.G,s.Gb=G,Gb; s.build(); return n
def _w(a):
    kind,bl,i,j,sg,ph=a; s=S_; s.c=np.zeros(s.n)
    if kind=='v': s.c[s.R(bl,i,i)]=sg*SC
    else:
        for k,v in s.rot(bl,i,j,ph)[1].items(): s.c[k]=sg*SC*v
    v,x,st=s.solve(s.fix); return a,(v/SC if np.isfinite(v) else v),st
def tighten(s,UB,rounds,NW,TL,thr,log=True,edges=None):
    global S_; t0=time.time()
    for r in range(rounds+1):
        s.cuts(); s.c=s.c0.copy(); v,x,st=s.solve(s.fix)
        if log: print('  round',r,'bound %.5f'%v,st,'mean |v|^2 width %.4f'%np.mean(np.concatenate([h-l for l,h in zip(s.lo,s.hi)])),'mean angle half width %.3f'%np.mean([s.ad[b][i,j] for b,B in enumerate(s.blocks) for i in range(len(B)) for j in range(i+1,len(B))]),'%.0fs'%(time.time()-t0),flush=True)
        if v>=thr or r==rounds or time.time()-t0>TL: return v,r
        s.cuts(UB); S_=s; Q=[]
        for bl,B in enumerate(s.blocks):
            N=len(B)
            for i in range(N):
                if s.hi[bl][i]-s.lo[bl][i]>1e-5: Q+=[('v',bl,i,i,1.,0.),('v',bl,i,i,-1.,0.)]
            E=[(i,j) for i in range(N) for j in range(i+1,N)] if edges is None else edges[bl]
            for i,j in E:
                ph=math.atan2(x[s.I(bl,i,j)],x[s.R(bl,i,j)]); Q+=[('a',bl,i,j,1.,ph),('a',bl,i,j,-1.,ph)]
        res={}
        with mp.get_context('fork').Pool(NW) as p:
            for a,v,st in p.imap_unordered(_w,Q,chunksize=1):
                if v==np.inf: return np.inf,r      # nothing feasible under the cutoff
                res[a]=v
        for (k,bl,i,j,sg,ph),v in res.items():
            if k=='v':
                if sg>0: s.lo[bl][i]=max(s.lo[bl][i],v-1e-9)
                else: s.hi[bl][i]=min(s.hi[bl][i],-v+1e-9)
        if any((l>h).any() for l,h in zip(s.lo,s.hi)): return np.inf,r
        for bl,B in enumerate(s.blocks):
            for i,j in {(a[2],a[3]) for a in res if a[0]=='a' and a[1]==bl}:
                ph=[a[5] for a in res if a[0]=='a' and a[1:4]==(bl,i,j)][0]; mn=math.sqrt(s.lo[bl][i]*s.lo[bl][j]); up=max(-res[('a',bl,i,j,-1.,ph)],0.); dn=max(-res[('a',bl,i,j,1.,ph)],0.)
                # true rank one point: |W|=v_i v_j >= mn, Im(W e^-i ph) in [-dn,up]; needs the angle to be within pi/2 of ph, i.e. Re>0: checked through the W lower cut below
                if up/mn<1 and dn/mn<1 and s.repos(bl,i,j,ph): 
                    hi_,lo_=ph+math.asin(up/mn)+1e-9,ph-math.asin(dn/mn)-1e-9; o=(s.am[bl][i,j]-s.ad[bl][i,j],s.am[bl][i,j]+s.ad[bl][i,j]); lo_,hi_=max(lo_,o[0]),min(hi_,o[1]); s.am[bl][i,j]=(lo_+hi_)/2; s.ad[bl][i,j]=(hi_-lo_)/2
def repos(s,bl,i,j,ph):   # prove Re(W_ij e^-i ph)>0 on the relaxation (once per pair)
    if not hasattr(s,'pos'): s.pos={}
    if (bl,i,j) in s.pos and s.ad[bl][i,j]<1.2: return True
    c=s.c.copy(); s.c=np.zeros(s.n)
    for k,v in s.rot(bl,i,j,ph)[0].items(): s.c[k]=SC*v
    v,x,st=s.solve(s.fix); s.c=c; s.pos[(bl,i,j)]=v>0; return v>0
T.repos=repos
if __name__=='__main__':
    nm,on,rd,NW,TL=sys.argv[1],set(sys.argv[2].split(',')),int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]); s=T(nm); s.setup(on); X=min([solx(s.P,z) for z in readsol(nm).values()],key=lambda x:objective(s.P,x)); UB=objective(s.P,X); print(nm,sorted(on),'cutoff',UB); 
    idx={}
    for bl,B in enumerate(s.blocks):
        for i in range(len(B)):
            for j in range(i+1,len(B)): idx[s.R(bl,i,j)]=(bl,i,j); idx[s.I(bl,i,j)]=(bl,i,j)
    ed=[sorted({idx[k][1:] for q in s.E for k in q if k in idx and idx[k][0]==bl}) for bl in range(len(s.blocks))]; print('lines per copy',[len(e) for e in ed],'free magnitudes',[int(sum(h-l>1e-5)) for l,h in zip(s.lo,s.hi)])
    if len(sys.argv)>6: ed=None
    print('RESULT',tighten(s,UB*(1+1e-7),rd,NW,TL,UB*(1-9e-5),edges=ed),'largest upper limit on |v|^2 %.3f (box %g)'%(max(h.max() for h in s.hi),BOX))
