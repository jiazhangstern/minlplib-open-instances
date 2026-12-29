"""branch and bound of sbbc.py with cuts made in every node (condcut.py).  A cut is stored with the splits it needs; it is used in every node whose splits imply them."""
import zlib; import cutpool; from cutpool import *; from condcut import CondSep
class BC(BB):
    STORE=None; KEEP=9000; GOALT=None; UNIT=150.
    def __init__(s,pp,NC=8,LOOK=3,REL=2,ITL=200,LMS=5,LMP=4,RND=3,GMIN=8.,TOL=.05):
        P=addcuts(pp.P0,[],()); BASE=[pp.cuts[j] for j in pp.base]; P=addcuts(pp.P0,[(c['k'],c['v'],c['d']) for c in BASE],range(len(BASE))); P['cpool']=[]; BB.__init__(s,P,'at',NC=NC,LOOK=LOOK,REL=REL,ITL=ITL); s.rule='exp'; s.pp=pp; s.CS=CondSep(pp.D,pp.C); s.LMS,s.LMP,s.RND,s.GMIN,s.TOL=LMS,LMP,RND,GMIN,TOL; P0=pp.P0; n1=P0['nn']; mp=np.full(n1+P0['nqq'],-1); mp[P0['kw']]=np.arange(P0['nw']); mp[P0['nw0']+P0['kz']]=P0['nw']+P0['ny']+np.arange(P0['nz'])
        for j,k in enumerate(P0['QPall']):
            if k in P0['qix']: mp[n1+j]=P0['qix'][k]
        s.mp=mp; s.cert={}; s.gid={}; s.back={}; s.wf=None; s.rf={}; s.lib={}; s.next=s.nw; s.recent={}; s.dirty=True; s.tcut=0.; s.ncut=0; s.nround=0; s.arcs=list(pp.C.X); bs=set(pp.base)
        for j,c in enumerate(pp.cuts):
            if j not in bs: s.store(c)
    def store(s,c):
        k=s.mp[c['k']]; m=k>=0; j=s.next; s.next+=1; s.lib[j]=(k[m],np.asarray(c['v'])[m],float(c['d']),tuple(tuple(z) for z in c.get('used',()))); s.recent[j]=s.nround; s.dirty=True
        if 'cells' in c: s.cert[j]=c
        return j
    def index(s):
        """matrix of the stored cuts, and which splits each of them needs"""
        if len(s.recent)>s.KEEP*1.3:
            o=sorted(s.recent,key=lambda j:-s.recent[j])[:s.KEEP]; s.recent={j:s.recent[j] for j in o}
        s.ids=np.array(sorted(s.recent)); L=[s.lib[j] for j in s.ids]; s.CM=sp.csr_matrix((np.concatenate([c[1] for c in L]),np.concatenate([c[0] for c in L]),np.cumsum([0]+[len(c[0]) for c in L])),shape=(len(L),s.n)) if L else sp.csr_matrix((0,s.n)); s.cr=np.array([c[2] for c in L],float); s.need={}
        for r,c in enumerate(L):
            for z in c[3]: s.need.setdefault(z,[]).append(r)
        s.need={z:np.array(r) for z,r in s.need.items()}; s.dirty=False
    def allowed(s,cu):
        """stored cuts that hold under the splits cu"""
        if s.dirty: s.index()
        T={}
        for l,kd,e,al,sg in cu:
            if kd==2: continue
            k=(l,kd,e,sg); T[k]=min(T.get(k,9),al) if sg==1 else max(T.get(k,-9),al)
        ok=np.ones(len(s.ids),bool)
        for (l,kd,e,al,sg),r in s.need.items():
            t=T.get((l,kd,e,sg))
            if t is None or (t>al if sg==1 else t<al): ok[r]=False
        return ok
    def forget(s,used=()):
        """drops cuts that are neither recent nor in use"""
        u=set(used)|set(s.recent); s.lib={j:c for j,c in s.lib.items() if j in u}; s.cert={j:c for j,c in s.cert.items() if j in u}; s.gid={j:c for j,c in s.gid.items() if j in u}; s.back={g:j for j,g in s.gid.items()}
    def rows(s,cuts,old=()): s.cp=s; return BB.rows(s,cuts,old)
    def __getitem__(s,j): return s.lib[j+s.nw][:3]          # rows() reads s.cp[e-nw]
    def separate(s,v,cu,x,viol=.05,most=40,rounds=4,least=.3):
        ok=s.allowed(cu)
        for r_ in range(rounds):
            d1=x[:s.nw]-s.Uk*x[s.qk]; d2=np.where(ok,s.CM@x-s.cr,-1.); k1=np.where(d1>viol)[0]; k2=np.where(d2>viol)[0]
            if len(k1)+len(k2)==0: break
            k1=k1[np.argsort(-d1[k1])][:most]; k2=k2[np.argsort(-d2[k2])][:most]; new=[(int(s.LL[j]),2,int(j),0.,0) for j in k1]+[(-1,2,int(s.ids[j]),0.,0) for j in k2]
            for j in k2: s.recent[int(s.ids[j])]=s.nround
            s.add(new); cu=cu+new; v2=s.run()
            if v2>=s.CUT: return v2,cu,None
            x=np.array(s.H.getSolution().col_value); g=v2-v; v=max(v,v2)
            if g<least: break
        return v,cu,x
    def newcuts(s,cu,x):
        t0=time.time(); g=s.pp.full(s,x); path=[c for c in cu if c[1]!=2]; R=[]; byl={}
        for c in path: byl.setdefault(c[0],[]).append(c)
        for l,t in s.arcs:
            c=s.CS.sep(g,l,byl.get(l,()),s.LMS,s.TOL,s.TOL,sub=(t,))
            if c is not None and c['vio']>s.TOL*.5: R.append(c)
        for l in range(s.nL if s.LMP else 0):
            c=s.CS.sep(g,l,byl.get(l,()),s.LMP,s.TOL,s.TOL)
            if c is not None and c['vio']>s.TOL*.5: R.append(c)
        s.tcut+=time.time()-t0; s.ncut+=len(R); s.nround+=1; return R
    LOG=None
    def cutloop(s,v,cu,x,rnd=None):
        """stored cuts, then rounds of new ones as long as they pay"""
        v,cu,x=s.separate(v,cu,x)
        if rnd is None and s.GOALT is not None: gap=(s.GOALT-v)/s.UNIT; rnd=int(np.clip(1+gap,1,s.RND)); gm=s.GMIN*(1. if gap<4 else .4)          # far from the goal more rounds pay
        else: gm=s.GMIN
        for r in range(s.RND if rnd is None else rnd):
            if v>=s.CUT: break
            R=s.newcuts(cu,x)
            if not R: break
            if s.LOG is not None: s.LOG+=R
            new=[(-1,2,s.store(c),0.,0) for c in R]; s.add(new); cu=cu+new; v2=s.run(); g=v2-v; v=max(v,v2)
            if v>=s.CUT: break
            x=np.array(s.H.getSolution().col_value); v,cu,x=s.separate(v,cu,x)
            if v>=s.CUT or g<gm: break
        return v,cu,x

    # ---- choice of the split: short trial solves for many candidates, full solves for the best ones, then other split points
    N1=int(os.environ.get("N1","16")); IT1=60; N2=int(os.environ.get("N2","3"))
    def opt(s,full):
        if s.__dict__.get('mode')!=full: s.mode=full; s.H.setOptionValue('simplex_dual_edge_weight_strategy',2 if full else 1); s.H.setOptionValue('simplex_scale_strategy',4)
    def run(s,it=2147483647): s.opt(it>1000); return BB.run(s,it)
    def pair(s,v,cuts,B,z,it,al=None):
        dv=[];K=[]; base=s.nr; al=z[4] if al is None else al
        for sg in (1,-1):
            s.add([(z[1],z[2],z[3],al,sg)],cuts); s.setb(B); q=s.run(it); dv.append(max(min(q,s.CUT)-v,0.)); K.append(s.getb() if it>1000 and q<s.CUT else None); s.cutdown(base)
        return dv,K
    def branch2(s,v,cuts,B,x):
        """returns split, gains, bases of the two halves"""
        if s.N2==0: r=s.branch(v,cuts,B,x); return None if r is None else (r[0],r[1],[B,B])
        C=s.cands(x); have={(c[0],c[1],pk4(c[2]),c[3]) for c in cuts if c[1]!=2}
        if have: C=[z for z in (z if (z[1],z[2],pk4(z[3]),z[4]) not in have else finer(z,x,s) for z in C) if z is not None and (z[1],z[2],pk4(z[3]),z[4]) not in have]
        if not C: return None
        s.epv=min(s.ep,s.KE*max(s.CUT-v,1e-6)) if s.KE else s.ep; C.sort(key=lambda z:-z[0]); L=[]
        for z in C[:s.N1]: dv,_=s.pair(v,cuts,B,z,s.IT1); L.append((s.score(dv,z),z))
        L.sort(key=lambda q:-q[0]); best=None; seen=set()
        for sc,z in L[:s.N2]:
            dv,K=s.pair(v,cuts,B,z,2147483647); sc=s.score(dv,z)
            if best is None or sc>best[0]: best=(sc,z[:5],dv,K)
            if v+min(dv)>=s.CUT-1e-9: break
        for _ in range(3):          # moves the split point towards the half that gains more
            sc,z,dv,K=best; al=z[4]
            if v+min(dv)>=s.CUT-1e-9: break
            if dv[0]<.4*dv[1]: a2=rd(al*.65)
            elif dv[1]<.4*dv[0]: a2=rd(al+.35*(1-al)) if al>.5 else rd(al*1.5)
            else: break
            if a2 in seen or a2==al or (z[1],z[2],pk4(z[3]),a2) in have: break
            seen.add(a2); d2,K2=s.pair(v,cuts,B,z,2147483647,a2); s2=s.score(d2,z)
            if s2<=sc: break
            best=(s2,z[:4]+(a2,),d2,K2)
        return best[1],best[2],best[3]

    # ---- cuts on disk with their certificates: a cut is known by (file, position), so that an open node can take its cuts along
    def out(s,cu):
        """the cuts among cu that are in the store or are written to it now"""
        G=[]
        for c in cu:
            if c[1]!=2 or c[0]!=-1: continue
            j=c[2]
            if j not in s.gid:
                if s.wf is None: s.wn='%d_%d'%(int(time.time()),os.getpid()); s.wf=open(s.STORE+'/'+s.wn+'.cut','ab')
                z=s.cert[j]; r=zlib.compress(pickle.dumps((np.asarray(z['k'],np.int32),np.asarray(z['v'],np.float32),float(z['d']),z['l'],z['act'],z['al'],z['be'],z['cells'],z['cond'],z['used']),protocol=4),1); o=s.wf.tell(); s.wf.write(len(r).to_bytes(4,'little')+r); s.wf.flush(); s.gid[j]=(s.wn,o); s.back[s.wn,o]=j; s.cert.pop(j)
            G.append(list(s.gid[j]))
        return G
    def get(s,G):
        """cuts from the store as rows for the LP"""
        R=[]
        for f,o in G:
            j=s.back.get((f,o))
            if j is None or j not in s.lib:
                if f not in s.rf: s.rf[f]=open(s.STORE+'/'+f+'.cut','rb')
                j=s.store(readcut(s.rf[f],o)); s.cert.pop(j,None); s.gid[j]=(f,o); s.back[f,o]=j
            s.recent[j]=s.nround; R.append((-1,2,j,0.,0))
        s.dirty=True; return R
def readcut(h,o):
    h.seek(o); n=int.from_bytes(h.read(4),'little'); return dict(zip(('k','v','d','l','act','al','be','cells','cond','used'),pickle.loads(zlib.decompress(h.read(n)))))
