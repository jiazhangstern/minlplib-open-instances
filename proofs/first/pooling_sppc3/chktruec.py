"""True solutions against a tree with cuts.  chktruec.py OUTDIR STAGE SECONDS MIXFILES...      environment as for vcut.py (INST, DATA, ROOT, CUTS, NETDIR), CUTOFF: the delivery limits hold for points better than this
Every stored mix (and random mixes near and far) gets its best deliveries by LP on the original network; the solution is followed down the tree to its end node; there it must satisfy every row the check uses in this node: network, splits, root cuts, and every stored cut whose splits are implied, all as proved by prove().  The proved value of the node must not exceed the value of the solution."""
import sys,time; out,stage,TL,files=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4:]; import vcut,bisect; from vcut import *
for k,x in enumerate(json.load(open(out+'/targets.json'))): TARGET[k+1]=x
vtree.TARGET.update(TARGET); b=os.environ['INST']; CUT=float(os.environ['CUTOFF']); front,closed,cnt=read(out,stage); S=sorted(closed+front); HT=hints(out,stage); F=vcut.init(b); sys.argv=['x',b]; import gs; a=gs.G(b); N=a.N
vf=os.environ.get('VALFILE'); V=np.load(vf) if vf else None          # proved values of the end nodes in the order of the check (sorted)
full_=full(model(b)); NR=full_['A'].shape[0]; rng=np.random.default_rng(5); t0=time.time(); Q=[]
for g in files:
    try: Q.append(np.load(g)['q'])
    except Exception: pass
print('stored mixes',len(Q),'end nodes',len(S),'root cuts proved',F.info,flush=True); j=n=inside=0; mr=mc=mn=ms=-9e9; seen=set(); wv=9e9; best=(9e9,); v0=9e9
while time.time()-t0<TL:
    q=Q[j%len(Q)].copy(); j+=1
    if j>len(Q):
        far=j%2; h=1. if far else .3
        for l in rng.choice(a.nL,int(rng.integers(1,a.nL+1 if far else 4)),replace=False): e=np.where(a.aq[:,1]==l)[0]; g=rng.dirichlet(np.full(len(e),.2)); q[e]=(1-h*rng.random())*q[e]+h*rng.random()*g; q[e]/=q[e].sum()
    y,z,v=a.stepY(q); y=np.maximum(y,0); z=np.maximum(z,0); w=q[N.qi]*y[N.yi]; tot=np.bincount(F.L,w,F.nL); qq=np.zeros(F.nq)
    for (l,i),k in F.qi.items(): e=np.where((a.aq[:,0]==i)&(a.aq[:,1]==l))[0]; qq[k]=q[e[0]]
    x=np.r_[w,z,qq]; val=float(full_['c']@x); cuts=[]; viol=full_['A']@x-full_['rhs']; net=float(viol[:NR-full_['nlim']].max()); lim=max(float(viol[NR-full_['nlim']:].max()) if full_['nlim'] else -9e9,float((x-full_['ub']).max())); assert lim<1e-6 or val>CUT,'a limit is broken by a point better than the cutoff'; n+=1; mn=max(mn,net)
    if lim>=1e-6: continue          # outside the limits: a point above the cutoff, need not lie in its node
    inside+=1
    while True:
        k=bisect.bisect_left(S,cuts); assert S[k][:len(cuts)]==cuts
        if len(S[k])==len(cuts): break
        l,kd,e,al=S[k][len(cuts)][:4]; p=F.P[l]; sh=(qq[F.qi[l,e]] if kd==0 else (w[p][F.T[p]==e].sum()/tot[l] if tot[l]>1e-9 else 0.)); cuts.append((l,kd,e,al,1 if sh<=al else -1))
    x2=np.r_[x,np.zeros(2*F.nL)]; mr=max(mr,float((F.A@x2-F.rhs).max())); st=[]
    for c in cuts: ms=max([ms]+[float(x2[i]@vv-rh) for i,vv,rh in F.split(c,st)]); st.append(c)
    C=F.hinted(HT.get(tuple(cuts),[]),cuts); mc=max([mc]+[float(x2[c['row'][0]]@c['row'][1]-c['row'][2]) for c in C])
    if V is not None: wv=min(wv,val-V[k]); best=min(best,(val,float(V[k]),len(cuts)))
    if max(mr,mc,ms)>1e-5+5*max(mn,0) or wv<-1e-6:          # mn: how far the solutions themselves (from an LP solver) break rows of the network
        print('CONFLICT value',val,'rows',mr,'splits',ms,'cuts',mc,'value minus node',wv,flush=True); break
    seen.add(k)
    if val<=v0: x0,v0=x,val
print('solutions followed',inside,'of',n,'(the others break a delivery limit and are above the cutoff); different end nodes',len(seen),'| largest excess: network rows %.1e, rows with root cuts %.1e, splits %.1e, stored cuts %.1e'%(mn,mr,ms,mc),'| smallest (value - proved value of its node) %.4f'%wv,'best (value, value of its node, splits)',best,'%.0fs'%(time.time()-t0))

# a small box around the best point followed: all splits share<=s+D, share>=s-D of every mix.  The value there must stay below the value of the point, however many cuts are added
for D in (.02,.002):
    cu=[]
    for (l,i),k in sorted(F.qi.items()):
        z=float(x0[F.nw+F.nz+k])
        if 0<round(z+D,4)<1: cu.append((l,0,i,round(z+D,4),1))
        if 0<round(z-D,4)<1: cu.append((l,0,i,round(z-D,4),-1))
    F.last=[]; t=time.time(); n0=F.nnew; r=F.value(cu,v0+50.,rounds=25,newmax=5); print('box of half width',D,'around the best point followed: value of the point %.4f, proved value of the box %.4f'%(v0,r[0]),'new cuts',F.nnew-n0,'OK' if r[0]<=v0+1e-6 else 'CONFLICT','%.0fs'%(time.time()-t),flush=True)
