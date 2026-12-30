"""Check of a tree whose search used cuts over pools (condcut.py).      vcut.py OUTDIR STAGE WORKERS [SAMPLE]       environment: INST, SEED, DATA (folder with net_, ub_y_, ub_t_, vrows_ files), ROOT (file of cuts made at the root), GOAL
The tree, the relaxation, the rows of a split and the weak-duality value with its rounding bound are those of vtree.py.  New: rows proved by prove() below.
prove(): for one pool l with mix q (sum q=1) and deliveries x_t, t in S, x_R = sum over its other terminals, w_it = q_i x_t, and V_jt >= 0 = everything else that source j sends to terminal t in S:
  sum_it a_it w_it + sum_i b_i q_i + sum_jt c_jt V_jt <= d
holds for every feasible point (under the splits named in the cut) if the box 0<=x<=X is covered by cells and in every cell there are multipliers y>=0 of expressions that are <=0 at every feasible point with x in the cell.
What is left after subtracting them is  sum_i q_i [ b_i + const_i + sum_t x_t L_it ] + sum_jt V_jt (c_jt - G_jt):  c is taken as the smallest G, and the bracket is linear in every x_t, so its maximum lies at the ends of the intervals.
Where the cut and the multipliers come from (condcut.py, an LP) does not matter: only what prove() computes is used.  A cut is used in an end node only if the splits of the node imply the splits it needs."""
import sys,os; sys.path.insert(0,os.environ.get('DATA','.')); import vtree; from vtree import *
if 'DATA' in os.environ: vtree.HERE=HERE=os.environ['DATA'].rstrip('/')+'/'
EPS=1e-12          # far above the relative rounding error (number of operations times 1.1e-16) of the sums in prove()
class Net_:
    """data of the pools, read from the rows of the network"""
    def __init__(s,m):
        s.m=m; d=json.load(open(HERE+'net_%s.json'%INST)); s.su,s.tu,s.pc=(np.array(d[k],float) for k in ('su','tu','pc')); s.zi,s.zt=np.array(d['zi']),np.array(d['zt']); I,L,T=m['I'],m['L'],m['T']; s.nS,s.nT,s.nL=len(s.su),len(s.tu),len(s.pc); A=m['A'][:m['mnet']].tocsr(); rhs=m['rhs'][:m['mnet']]; s.Q=[[] for _ in range(s.nT)]; src=np.r_[I,s.zi]; ter=np.r_[T,s.zt]
        for r in range(A.shape[0]):
            j=A.indices[A.indptr[r]:A.indptr[r+1]]; v=A.data[A.indptr[r]:A.indptr[r+1]]
            if len(j)==0 or j.max()>=len(src): continue
            t=set(ter[j].tolist())
            if len(t)==1 and rhs[r]==0:          # quality row of a terminal: one coefficient per source; a source without an entry has the coefficient 0
                t=t.pop(); g=np.zeros(s.nS); g[src[j]]=v; e=np.zeros(len(src)); e[j]=v; o=np.where(ter==t)[0]; assert np.array_equal(e[o],g[src[o]]); s.Q[t].append(g)          # the same coefficient on every flow of a source into t
        s.Q=[np.array(q).reshape(-1,s.nS) for q in s.Q]
        s.pool=[]
        for l in range(s.nL): p=np.where(L==l)[0]; il=np.unique(I[p]); T_=sorted(set(T[p].tolist())); s.pool.append(dict(il=il,T=T_,jq=np.array([m['nw']+m['nz']+m['qi'][l,int(i)] for i in il]),pos={int(i):k for k,i in enumerate(il)}))
        s.into=[np.r_[np.where(T==t)[0],m['nw']+np.where(s.zt==t)[0]] for t in range(s.nT)]; s.src=src; s.lp=np.r_[L,np.full(len(s.zi),-1)]
def covered(lo,hi,C):
    """do the boxes C cover the box lo..hi?  (they come from cutting it again and again; anything that is not seen to be covered counts as not covered)"""
    if any(np.all(c[0]<=lo) and np.all(c[1]>=hi) for c in C): return True
    for t in range(len(lo)):
        for v in sorted({float(c[0][t]) for c in C}|{float(c[1][t]) for c in C}):
            if lo[t]<v<hi[t] and all(c[1][t]<=v or c[0][t]>=v for c in C):
                h=hi.copy(); h[t]=v; k=lo.copy(); k[t]=v; return covered(lo,h,[c for c in C if c[1][t]<=v]) and covered(k,hi,[c for c in C if c[0][t]>=v])
    return False
def prove(N,l,S,a,b,cells,cond):
    """S: terminals of pool l; a: inputs x (S, rest), b: inputs; cells: (lo,hi,{expression: multiplier}); cond: splits of pool l.  returns the row (columns, values, right side, splits that were needed) or None"""
    P=N.pool[l]; il=P['il']; ni=len(il); assert len(set(S))==len(S) and set(S)<=set(P['T']); rest=[t for t in P['T'] if t not in S]; nS=len(S); m=nS+(1 if rest else 0); a=np.asarray(a,float); b=np.asarray(b,float); assert a.shape==(ni,m) and b.shape==(ni,); UY=N.m['UY']; X=np.array([min(UY[l,t],N.pc[l]) for t in S]+([min(sum(UY[l,t] for t in rest),N.pc[l])] if rest else [])); assert all(c[0]==l and c[1] in (0,1) and c[4] in (1,-1) for c in cond)
    cells=[(np.asarray(lo,float),np.where(np.asarray(hi)>=X-1e-5,X,hi),Y) for lo,hi,Y in cells]          # cells that end just below the limit (made with a limit of another run) are stretched to it; everything below is computed for the stretched cell
    if not covered(np.zeros(m),X,cells): return None
    f=[c[4]*((il==c[2])-c[3]) if c[1]==0 else None for c in cond]; g=[]
    for c in cond:          # share of terminal c[2] in the deliveries: only usable if the terminal is one of S
        if c[1]==1 and c[2] in S: z=np.full(m,-c[3]); z[S.index(c[2])]+=1.; g.append(c[4]*z)
        else: g.append(None)
    cm=np.full((N.nS,nS),np.inf); d=-np.inf; need=set()
    for lo,hi,Y in cells:
        Lx=a.copy(); mg=abs(a); k0=b.copy(); mk=abs(b); G=np.zeros((N.nS,nS)); mG=np.zeros((N.nS,nS))
        for z,y in Y.items():
            if not y>=0: return None
            k=z[0]
            if k in 'HUW': need.add(z[1])
            if k=='X': need|={z[1],z[2]}
            if k=='D': t=z[1]; Lx[:,t]-=y; mg[:,t]+=y; v=y*N.tu[S[t]]; k0+=v; mk+=v; G[:,t]+=y; mG[:,t]+=y          # sum of all flows into t <= its limit
            elif k=='Q': t,r=z[1],z[2]; q=y*N.Q[S[t]][r]; Lx[:,t]-=q[il]; mg[:,t]+=abs(q[il]); G[:,t]+=q; mG[:,t]+=abs(q)          # quality row r of terminal t
            elif k=='P': Lx-=y; mg+=y; v=y*N.pc[l]; k0+=v; mk+=v          # sum of the deliveries <= pool limit
            elif k=='S': i=z[1]; Lx[i]-=y; mg[i]+=y; v=y*N.su[il[i]]; k0+=v; mk+=v; G[il[i]]+=y; mG[il[i]]+=y          # supply of source i
            elif k=='H': c,i=z[1],z[2]; Lx[i]-=y*g[c]; mg[i]+=y*abs(g[c])          # q_i * (split on a terminal) <= 0
            elif k in 'UW':          # (split on a source) * (x_t-lo_t)/(hi_t-lo_t) <= 0   and   * (hi_t-x_t)/(hi_t-lo_t) <= 0
                c,t=z[1],z[2]; w=hi[t]-lo[t]; assert w>0; q=y*f[c]/w; sg,e=(1.,lo[t]) if k=='U' else (-1.,hi[t]); Lx[:,t]-=sg*q; mg[:,t]+=abs(q); k0+=sg*q*e; mk+=abs(q*e)
            elif k=='X': c1,c0=z[1],z[2]; q=y*f[c0][:,None]*g[c1][None]; Lx+=q; mg+=abs(q)          # product of two factors <= 0 is >= 0
            else: raise ValueError(k)
        cm=np.minimum(cm,G-EPS*mG); top=k0+np.maximum(lo*Lx,hi*Lx).sum(1)+EPS*(mk+(mg*hi).sum(1)); d=max(d,float(top.max()))
    m_=N.m; I,L,T=m_['I'],m_['L'],m_['T']; col=[];val=[]
    for j,t in enumerate(S): o=N.into[t]; own=N.lp[o]==l; p=o[own]; col.append(p); val.append(a[[P['pos'][int(i)] for i in N.src[p]],j]); p=o[~own]; col.append(p); val.append(cm[N.src[p],j])
    for t in rest: o=N.into[t]; p=o[N.lp[o]==l]; col.append(p); val.append(a[[P['pos'][int(i)] for i in N.src[p]],nS])
    col.append(P['jq']); val.append(b); return np.concatenate(col),np.concatenate(val),float(np.nextafter(d,np.inf)),[tuple(cond[k]) for k in sorted(need)]
def implied(path,need):
    """do the splits of the path imply the splits need?"""
    return all(any(p[0]==l and p[1]==k and p[2]==e and p[4]==sg and (p[3]<=al if sg==1 else p[3]>=al) for p in path) for l,k,e,al,sg in need)
def hints(out,stage):
    """which stored cuts the search used in every end node: {splits: [(file, position), ...]}.  Only a hint: every cut is proved again, and a missing or wrong hint costs time only"""
    H={}; items={0:[]}
    if not os.path.isdir(out+'/cuts'): return H
    for k in range(1,stage+1):
        L={}; new=[]
        try:
            for l in open(out+'/lc_%d.jsonl'%k): z=json.loads(l); L[z[0]]=z[1:]
        except (OSError,ValueError): pass
        nxt=len(items)
        for l in open(out+'/tree_%d.jsonl'%k):
            if not l.strip(): continue
            i,o=json.loads(l); g=L.get(i,[[],[]]); a=iter(g[0]); b=iter(g[1] if len(g)>1 else []); st=[items.pop(i)]
            for q in o:
                cu=st.pop()
                if q==0: H[tuple(cu)]=next(b,[])
                elif isinstance(q[0],int) and len(q)==2:
                    c=next(a,[])
                    if q[1]>=TARGET[k] or q[0]==2: new.append(cu); H[tuple(cu)]=c
                    else: items[nxt]=cu; nxt+=1
                else: st.append(cu+[(*q,-1)]); st.append(cu+[(*q,1)])
        items=dict(enumerate(new))
    return H
class Store:
    """the cuts written by the search (bbc.py)"""
    def __init__(s,d): s.d,s.f=d,{}
    def get(s,g):
        import zlib
        if g[0] not in s.f: s.f[g[0]]=open(s.d+'/'+g[0]+'.cut','rb')
        h=s.f[g[0]]; h.seek(g[1]); n=int.from_bytes(h.read(4),'little'); return dict(zip(('k','v','d','l','act','al','be','cells','cond','used'),pickle.loads(zlib.decompress(h.read(n)))))
class Pack:
    """the same in the compact form of packcuts.py: PREFIX_00.pkl.xz ..., PREFIX_use.npz (numbers of the cuts of every end node, end nodes sorted)"""
    def __init__(s,p): z=np.load(p+'_use.npz'); s.p,s.ptr,s.idx,s.n,s.f=p,z['ptr'],z['idx'],int(z['n']),{}
    def hints(s,L): assert len(L)==len(s.ptr)-1,'made for another stage'; return {tuple(c):[(int(j),) for j in s.idx[s.ptr[k]:s.ptr[k+1]]] for k,c in enumerate(L)}
    def get(s,g):
        import lzma
        j=g[0]; k=j//s.n
        if k not in s.f:
            if len(s.f)>5: s.f.pop(next(iter(s.f)))
            s.f[k]=pickle.load(lzma.open(s.p+'_%02d.pkl.xz'%k))
        t=s.f[k][j%s.n]; return dict(l=t[0],act=t[1],al=np.float64(t[2]),be=np.float64(t[3]),cells=[(np.float64(lo),np.float64(hi),dict(zip(q,map(float,v)))) for lo,hi,q,v in t[4]],cond=[tuple(z) for z in t[5]])
def store(p): return Pack(p) if os.path.exists(p+'_use.npz') else Store(p)
class CLeaf(Leaf):
    KEEP=4000
    def setup(s,N,root,gen):
        s.N,s.gen=N,gen; s.lib=[]; s.last=[]; s.nnew=s.nbad=0; s.rootrows=len(root); s.mat=None; s.stamp=0; s.store=None; s.known={}; s.nhint=0
        s.H.setOptionValue('simplex_dual_edge_weight_strategy',2); s.H.setOptionValue('simplex_scale_strategy',4); s.H.run(); s.bst=[(0,[],s.H.getBasis())]          # only for speed: every LP starts at least from the basis of the root
    def hinted(s,G,cuts):
        """stored cuts, proved here"""
        R=[]
        for g in G:
            g=tuple(g)
            if g not in s.known:
                try: c=s.store.get(g); r=prove(s.N,c['l'],[s.N.pool[c['l']]['T'][a] for a in c['act']],c['al'],c['be'],c['cells'],c['cond'])
                except (OSError,EOFError,ValueError,KeyError,AssertionError): r=None
                if r is None: s.nbad+=1; z=None
                else: k=abs(r[1])>0; z=dict(row=(r[0][k],r[1][k],r[2]),need=r[3],use=s.stamp); s.nhint+=1
                if len(s.known)>20000: s.known={}
                s.known[g]=z
            z=s.known[g]
            if z is not None and implied(cuts,z['need']): R.append(z)
        return R
    def refresh(s):
        if len(s.lib)>s.KEEP*1.25: s.lib.sort(key=lambda c:-c['use']); s.lib=s.lib[:s.KEEP]
        s.CM=sp.csr_matrix((np.concatenate([c['row'][1] for c in s.lib]),np.concatenate([c['row'][0] for c in s.lib]),np.cumsum([0]+[len(c['row'][0]) for c in s.lib])),shape=(len(s.lib),s.N_)) if s.lib else sp.csr_matrix((0,s.N_)); s.cr=np.array([c['row'][2] for c in s.lib]); s.mat=len(s.lib)
    def put(s,R): st=np.cumsum([0]+[len(q[0]) for q in R]); s.H.addRows(len(R),np.full(len(R),-inf),np.array([q[2] for q in R],float),int(st[-1]),st[:-1].astype(np.int32),np.concatenate([q[0] for q in R]).astype(np.int32),np.concatenate([q[1] for q in R]))
    def prune(s,extra,cu):
        """rows without a price leave the LP"""
        y=np.array(s.H.getSolution().row_dual)[s.nr:]; k=np.where(y>-1e-9)[0]
        if len(k)>60: s.H.deleteRows(len(k),(s.nr+k).astype(np.int32)); keep=np.ones(len(extra),bool); keep[k]=False; extra=[q for q,z in zip(extra,keep) if z]; cu=[q for q,z in zip(cu,keep) if z]
        return extra,cu
    def value(s,cuts,goal,rounds=40,nx=0,newmax=12,G=()):
        s.stamp+=1; stop=goal+.02; s.start(cuts,nx,stop); extra=[]; cu=[]; c0=s.hinted(G,cuts) if G else [c for c in s.last if implied(cuts,c['need'])]
        if c0: extra=[c['row'] for c in c0]; cu=list(c0); s.put(extra)
        v,er=s.bound(extra,stop); new=0; hist=[]
        for r in range(rounds):
            if v>=goal: break
            x=np.array(s.H.getSolution().col_value); extra,cu=s.prune(extra,cu); R=[];C=[]
            d=x[:s.nw]-s.uw*x[s.jq]; k=np.where(d>1e-3)[0]; k=k[np.argsort(-d[k])][:60]; R+=[(np.array([p,s.jq[p]]),np.array([1.,-s.uw[p]]),0.) for p in k]; C+=[None]*len(k)
            if s.mat!=len(s.lib): s.refresh()
            d=s.CM@x-s.cr; k=np.where(d>.02)[0]; k=[j for j in k[np.argsort(-d[k])] if implied(cuts,s.lib[j]['need'])][:60]; R+=[s.lib[j]['row'] for j in k]; C+=[s.lib[j] for j in k]; hist.append(v)
            if len(R)<5 or len(hist)>2 and hist[-1]-hist[-3]<.05*(goal-hist[-1]):
                if new>=newmax: break
                new+=1; hist=[]
                for c in s.gen(x[:s.nw+s.nz+s.nq],cuts):
                    row=prove(s.N,c['l'],[s.N.pool[c['l']]['T'][a] for a in c['act']],c['al'],c['be'],c['cells'],c['cond'])
                    if row is None: s.nbad+=1; continue
                    if row[1]@x[row[0]]-row[2]<.01: continue
                    k_=abs(row[1])>0; z=dict(row=(row[0][k_],row[1][k_],row[2]),need=row[3],use=s.stamp); s.lib.append(z); R.append(z['row']); C.append(z); s.nnew+=1
                s.mat=None
            if not R: break
            for c in C:
                if c: c['use']=s.stamp
            s.put(R); extra+=R; cu+=C; v2,e2=s.bound(extra,stop)
            if v2>v: v,er=v2,e2
        y=np.array(s.H.getSolution().row_dual)[s.nr:]; s.last=[c for c,p in zip(cu,y) if c and p<-1e-9]
        if extra: s.H.deleteRows(len(extra),np.arange(s.nr,s.nr+len(extra),dtype=np.int32))
        return v,er
def full(m):
    """the relaxation of vtree.py; the number of rows of the network is kept"""
    m['mnet']=m['A'].shape[0]-m['nq']-m['nlim']; return m
def rootrows(N,f):
    """cuts made at the root, proved again here; returned as rows"""
    q=pickle.load(open(f,'rb')); R=[]; bad=0; tight=set(q['base'])
    for j,c in enumerate(q['cuts']):
        r=prove(N,c['l'],[N.pool[c['l']]['T'][a] for a in c['act']],c['al'],c['be'],c['cells'],[])
        if r is None or r[3]: bad+=1; continue
        R.append((r[:3],j in tight))
    return R,bad
def init(b):
    global LF,INST; INST=b; m=full(model(b)); N=Net_(m); f=os.environ.get('ROOT'); R,bad=rootrows(N,f) if f else ([],0); B=[r for r,t in R if t]; vr=np.load(HERE+'vrows_%s.npy'%b)
    if B: k=[abs(r[1])>0 for r in B]; A=sp.csr_matrix((np.concatenate([r[1][z] for r,z in zip(B,k)]),np.concatenate([r[0][z] for r,z in zip(B,k)]),np.cumsum([0]+[int(z.sum()) for z in k])),shape=(len(B),m['n'])); vr=np.r_[vr,m['A'].shape[0]+np.arange(len(B))]; m['A']=sp.vstack([m['A'],A]).tocsr(); m['rhs']=np.r_[m['rhs'],[r[2] for r in B]]
    import condcut,cutlib; D=cutlib.load(b); C=cutlib.Cutter(D,json.load(open(HERE+'ub_y_%s.json'%b)),4); CS=condcut.CondSep(D,C); LS,LP=int(os.environ.get('LMS','6')),int(os.environ.get('LMP','6'))
    def gen(x,cuts):
        by={}; [by.setdefault(c[0],[]).append(c) for c in cuts]; out=[]
        for l,t in C.X:
            c=CS.sep(x,l,by.get(l,()),LS,.02,.02,sub=(t,)); out+=[c] if c is not None else []
        for l in range(D['nL']): c=CS.sep(x,l,by.get(l,()),LP,.02,.02); out+=[c] if c is not None else []
        return out
    LF=CLeaf(m,vr); LF.setup(N,B,gen); LF.lib=[dict(row=(r[0][abs(r[1])>0],r[1][abs(r[1])>0],r[2]),need=[],use=0) for r,t in R if not t]; LF.info=(len(R),bad,len(B)); LF.store=store(os.environ['CUTS']) if 'CUTS' in os.environ else None; return LF
def job(a): k,L=a; t=time.time(); R=[LF.value(c,g,nx=common(c,L[j+1][0]) if j+1<len(L) else 0,newmax=int(os.environ.get('NEWMAX','12')),G=h) for j,(c,g,h) in enumerate(L)]; return k,[r[0] for r in R],max(r[1] for r in R),LF.nnew,LF.nbad,time.time()-t
def job2(a):
    """second pass: one end node alone, without what is left from other nodes, with more rounds; up to three tries with other seeds of the LP solver.  Every value is a proved one, so the largest counts"""
    k,(c,g,h)=a; t=time.time(); v=e=None; s0=int(os.environ.get('SEED','7'))
    for r in range(3):
        LF.last=[]; LF.H.clearSolver(); LF.H.setOptionValue('random_seed',s0+1000*r); v1,e1=LF.value(c,g,rounds=120*(r+1),newmax=40*(r+1),G=h)
        if v is None or v1>v: v,e=v1,e1
        if v>=g: break
    LF.H.setOptionValue('random_seed',s0); return k,[v],e,LF.nnew,LF.nbad,time.time()-t
if __name__=='__main__':
    out,stage,nw=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); smp=int(sys.argv[4]) if len(sys.argv)>4 else 0; b=INST=os.environ['INST']; TG=json.load(open(out+'/targets.json'))
    for k,x in enumerate(TG): TARGET[k+1]=x
    vtree.TARGET.update(TARGET); goal=float(os.environ.get('GOAL',TG[stage-1])); t0=time.time(); front,closed,cnt=read(out,stage); print('tree complete: nodes',cnt,'closed',len(closed),'open',len(front),'%.0fs'%(time.time()-t0),'goal',goal,flush=True); L=closed+front; Z=store(os.environ['CUTS']) if 'CUTS' in os.environ else None; HT={} if Z is None else Z.hints(sorted(L)) if isinstance(Z,Pack) else hints(out,stage); del Z
    if smp: j=np.random.default_rng(1).choice(len(L),min(smp,len(L)),replace=False); L=[L[x] for x in j]
    L=sorted(L); L=[(c,goal,HT.get(tuple(c),[])) for c in L]; print('end nodes with stored cuts',sum(len(q[2])>0 for q in L),'cuts per end node %.0f'%np.mean([len(q[2]) for q in L]),flush=True); V=np.full(len(L),np.nan); er=0.; t0=last=time.time(); sd=os.environ.get('SEED','7'); tag=('_s'+sd if sd!='7' else '')+('_sample' if smp else ''); f=out+'/cut_check_%d%s.jsonl'%(stage,tag); B_=int(os.environ.get('BLOCK','10')); new=bad=0
    if os.path.exists(f) and not smp:
        for q in open(f):
            try: k,v,e,h=json.loads(q)
            except ValueError: continue
            if h==len(L): V[k:k+len(v)]=np.fmax(V[k:k+len(v)],v); er=max(er,e)
    J=[(k,L[k:k+B_]) for k in range(0,len(L),B_) if not np.isfinite(V[k:k+B_]).all()]; g=open(f,'a'); g.write('\n')
    with mp.Pool(nw,initializer=init,initargs=(b,)) as po:
        for k,v,e,n1,n2,dt in po.imap_unordered(job,J):
            V[k:k+len(v)]=np.fmax(V[k:k+len(v)],v); er=max(er,e); bad=max(bad,n2); g.write(json.dumps([k,v,e,len(L)])+'\n'); g.flush()
            if time.time()-last>60: last=time.time(); z=V[np.isfinite(V)]; print('  %.0fs'%(time.time()-t0),len(z),'of',len(L),'smallest %.4f'%z.min(),'below the goal',int((z<goal).sum()),'cuts that were not proved',bad,flush=True)
        J=[(int(k),L[k]) for k in np.where(~(V>=goal))[0]]
        if J: print('second pass: end nodes below the goal',len(J),'smallest %.4f'%np.nanmin(V),flush=True)
        for k,v,e,n1,n2,dt in po.imap_unordered(job2,J):
            print('  end node',k,'%.4f -> %.4f'%(V[k],v[0]),'%.0fs'%dt,flush=True); V[k]=np.fmax(V[k],v[0]); er=max(er,e); bad=max(bad,n2); g.write(json.dumps([k,v,e,len(L)])+'\n'); g.flush()
    g.close(); assert np.isfinite(V).all(); np.save(out+'/cut_values_%d%s.npy'%(stage,tag),V); print('PROVED VALUES: all end nodes >= %.4f'%V.min(),'below the goal',int((V<goal).sum()),'largest rounding-error bound %.1e'%er,'nodes checked',len(L),'of',len(closed)+len(front),'cuts that were not proved (not used)',bad,'%.0fs'%(time.time()-t0))
