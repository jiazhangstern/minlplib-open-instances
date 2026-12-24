"""cap2.py name copies workers seconds : installation search with all copies, then every surviving choice is settled by alternating range tightening copy by copy;
the copies exchange proved ranges of the shared capacities and the proved least cost."""
from cap1 import *; import cap1, multiprocessing as mp, pickle, os
def _w2(a):
    kind,bl,i,j,sg,ph=a; s=S2; s.c=np.zeros(s.n)
    if kind=='v': s.c[s.R(bl,i,i)]=sg*SC
    elif kind=='q': s.c[i]=sg*SC
    else:
        for k,v in s.rot(bl,i,j,ph)[1].items(): s.c[k]=sg*SC*v
    v,x,st=s.solve(s.fix); return a,(v/SC if np.isfinite(v) else v),st
def rnd(s,UB,L,q,NW,ed):
    """one round on copy s; q: name->[lo,hi]; returns status 'inf' or least cost"""
    global S2; s.G0=list(s.G00); s.Gb0=list(s.Gb00); nm={s.P.vn[s.y[c]]:c for c in range(len(s.y))}
    for n,(l,h) in q.items(): c=nm[n]; s.G0+=[{c:1.},{c:-1.}]; s.Gb0+=[h,-l]
    s.G0.append({k:-s.c0[k]/SC for k in np.where(s.c0)[0]}); s.Gb0.append(-L/SC); s.cuts(UB); s.c=s.c0.copy(); v,x,st=s.solve(s.fix)
    if v==np.inf or v>UB: return np.inf
    if x is None: return L
    S2=s; Q=[]
    for bl,B in enumerate(s.blocks):
        for i in range(len(B)):
            if s.hi[bl][i]-s.lo[bl][i]>1e-5: Q+=[('v',bl,i,i,1.,0.),('v',bl,i,i,-1.,0.)]
        for i,j in ed[bl]: ph=math.atan2(x[s.I(bl,i,j)],x[s.R(bl,i,j)]); Q+=[('a',bl,i,j,1.,ph),('a',bl,i,j,-1.,ph)]
    Q+=[('q',0,nm[n],0,sg,0.) for n in q for sg in (1.,-1.) if q[n][1]-q[n][0]>1e-5]; res={}
    with mp.get_context('fork').Pool(NW) as p:
        for a,w,st in p.imap_unordered(_w2,Q,chunksize=2):
            if w==np.inf: return np.inf
            res[a]=w
    inv={c:n for n,c in nm.items()}
    for (k,bl,i,j,sg,ph),w in res.items():
        if k=='v':
            if sg>0: s.lo[bl][i]=max(s.lo[bl][i],w-1e-9)
            else: s.hi[bl][i]=min(s.hi[bl][i],-w+1e-9)
        if k=='q': n=inv[i]; q[n]=[max(q[n][0],w-1e-9),q[n][1]] if sg>0 else [q[n][0],min(q[n][1],-w+1e-9)]
    if any((l>h).any() for l,h in zip(s.lo,s.hi)) or any(l>h for l,h in q.values()): return np.inf
    for bl,B in enumerate(s.blocks):
        for i,j in {(a[2],a[3]) for a in res if a[0]=='a' and a[1]==bl}:
            ph=[a[5] for a in res if a[0]=='a' and a[1:4]==(bl,i,j)][0]; mn=math.sqrt(s.lo[bl][i]*s.lo[bl][j]); up=max(-res[('a',bl,i,j,-1.,ph)],0.); dn=max(-res[('a',bl,i,j,1.,ph)],0.)
            if mn>0 and up/mn<1 and dn/mn<1 and s.repos(bl,i,j,ph):
                hi_,lo_=ph+math.asin(up/mn)+1e-9,ph-math.asin(dn/mn)-1e-9; o=(s.am[bl][i,j]-s.ad[bl][i,j],s.am[bl][i,j]+s.ad[bl][i,j]); lo_,hi_=max(lo_,o[0]),min(hi_,o[1])
                if lo_>hi_: return np.inf
                s.am[bl][i,j]=(lo_+hi_)/2; s.ad[bl][i,j]=(hi_-lo_)/2
    return max(v,L)
def settle(nm,cs,on,UB,thr,NW,rounds=12,TL=400,log=False,L=0.):
    S=[make(nm,c) for c in cs]; t=time.time(); q=None
    for s in S: s.setup(on); s.G00,s.Gb00=list(s.G0),list(s.Gb0); s.ed=lines(s)
    q={}
    s=S[0]; cap=[k for k in range(s.P.m) if len(s.P.J[k])==2 and any(j in set(s.P.int) for j in s.P.J[k])]        # x - u*b <= 0
    for k in cap:
        j=[j for j in s.P.J[k] if j not in set(s.P.int)][0]; b=[b for b in s.P.J[k] if b in set(s.P.int)][0]
        if s.P.vn[b] in on: q[s.P.vn[j]]=[0.,-s.P.J[k][b]/s.P.J[k][j]]
    for r in range(rounds):
        for c,s in zip(cs,S):
            v=rnd(s,UB*(1+1e-7),L,q,NW,s.ed)
            if log: print('   round',r,'copy',c,'cost >= %.4f'%v,'mean |v|^2 width %.4f'%np.mean(np.concatenate([h-l for l,h in zip(s.lo,s.hi)])),{n:(round(a,4),round(b,4)) for n,(a,b) in q.items()},'%.0fs'%(time.time()-t),flush=True)
            if v==np.inf: return np.inf,(r,c)
            L=max(L,v)
            if L>=thr: return L,(r,c)
        if time.time()-t>TL: break
    global LAST; LAST=(S,q,L); return L,(r,'stop')
def _i2(nm): 
    global M2; capsdp.read=cap1._read; M2=M(nm); linsoc(M2) if M2.soc else 0
def _j2(fx): return M2.solve(fx)[:3]
if __name__=='__main__':
    nm=sys.argv[1]; cs=list(map(int,sys.argv[2].split(','))); NW=int(sys.argv[3]); TL=float(sys.argv[4]); P,X,UB=full(nm); thr=UB*(1-9e-5); t0=time.time(); SF='runs/cap2_%s.pkl'%nm
    if len(sys.argv)>5: print(settle(nm,cs,set(sys.argv[5].split(',')),UB,thr,NW,log=True)); sys.exit()
    capsdp.read=cap1._read; s=M(nm); (linsoc(s) if s.soc else 0); B=s.bin; name=lambda fx:sorted(s.P.vn[s.y[i]] for i in fx if fx[i]>.5); pool=mp.get_context('fork').Pool(NW,_i2,(nm,)); v,x,st=s.solve(); print(nm,'UB %.6f threshold %.6f root %.4f'%(UB,thr,v),flush=True); O=[({},x,v)]; leaves=[]; nd=1; low=np.inf; tp=time.time()
    while O and time.time()-t0<TL:
        J=[]
        while O and len(J)<4*NW:
            fx,x,v=O.pop(); f=[(abs(x[i]-.5),i) for i in B if i not in fx] if x is not None else [(0,i) for i in B if i not in fx]
            if not f: leaves.append((v,name(fx))); continue
            i=min(f)[1]; J+=[({**fx,i:a},v) for a in (0.,1.)]
        for (fx,v0),(v,x,st) in zip(J,pool.map(_j2,[q[0] for q in J],chunksize=1)):
            nd+=1
            if v<thr: O.append((fx,x,max(v,v0)))
            else: low=min(low,v)
        if time.time()-tp>30: tp=time.time(); print('  nodes',nd,'open',len(O),'leaves below',len(leaves),'%.0fs'%(tp-t0),flush=True)
    pool.close(); leaves.sort(); print('installation search: nodes',nd,'open',len(O),'leaves below threshold',len(leaves),'smallest pruned %.4f'%low,'%.0fs'%(time.time()-t0),flush=True); pickle.dump((O,leaves,low,nd),open(SF,'wb')); left=[]
    for v,on in leaves:
        if time.time()-t0>TL: left.append((v,on)); continue
        w,h=settle(nm,cs,set(on),UB,thr,NW,L=v); low=min(low,max(w,v)); print('  leaf',on,'relaxed %.4f -> %.4f'%(v,w),h,'ok' if w>=thr else 'STILL OPEN','%.0fs'%(time.time()-t0),flush=True)
        if w<thr: left.append((w,on))
    print('RESULT',nm,'PROVED' if not O and not left else 'OPEN','bound %.6f'%min(low,UB),'gap %.2e'%((UB-min(low,UB))/UB),'nodes',nd,'left',left[:8],'%.0fs'%(time.time()-t0),flush=True)
