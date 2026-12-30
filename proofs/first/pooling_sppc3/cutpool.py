"""cut pool of a case.   pool.py INST CUT G ROOTTIME NODES TARGET OUT      environment DATA: folder with rng_, rowuse_, ub_y_ files
1. rounds of cuts at the root; 2. NODES random nodes on the way down (depth-first descents with random children up to TARGET), every one with rounds of new cuts."""
import pickle,json; from sbbc import *; import cutlib
class Pool:
    def __init__(s,b,CUT,G,cuts=()):
        s.b,s.CUT=b,CUT; s.D=cutlib.load(b); lim=json.load(open(HERE+'ub_y_%s.json'%b)); s.C=cutlib.Cutter(s.D,lim,G); s.cuts=[cutlib.pack(c) for c in cuts]; P=build(b,CUT); P=mixes(P,P['cap'],False); s.P0=slim(P,.005) if os.path.exists(HERE+'rowuse_%s.npz'%b) else P; s.base=[]
    def bb(s,**kw):
        P=addcuts(s.P0,[(c['k'],c['v'],c['d']) for c in s.cuts],s.base); W=BB(P,'at',**{**dict(NC=8,LOOK=3,REL=2,ITL=200),**kw}); W.rule='exp'; return W
    def full(s,W,x): P=s.P0; g=np.zeros(P['nn']+P['nqq']); g[P['kw']]=x[:P['nw']]; g[P['nw0']+P['kz']]=x[P['nw']+P['ny']:P['nw']+P['ny']+P['nz']]; g[[P['nn']+j for j,k in enumerate(P['QPall']) if k in P['qix']]]=x[[P['qix'][k] for k in P['QPall'] if k in P['qix']]]; return g
    def put(s,W,new):
        """new cuts go into the pool; returned as rows for the LP of W"""
        k0=len(s.cuts); s.cuts+=[cutlib.pack(c) for c in new]; P=s.P0
        T=addcuts(s.P0,[(c['k'],c['v'],c['d']) for c in s.cuts[k0:]])['cpool']; W.setpool(W.cp+T); return [(-1,2,W.nw+k0+j,0.,0) for j in range(len(new))]
    def root(s,TL,say=20):
        W=s.bb(); v=W.run(); t0=time.time(); cu=[]; H=[(v,time.time())]; last=0
        while time.time()-t0<TL:
            x=np.array(W.H.getSolution().col_value); v,cu,x=W.separate(v,cu,x,viol=.02,most=100,rounds=20,least=.05); new=s.C.all(s.full(W,x),1e-3)
            if not new: break
            k0=len(s.cuts); r=s.put(W,new); W.add(r); cu+=r; v=W.run(); H.append((v,time.time()))
            if len(H)%5==0: B=W.getb(); cu,B=W.purge(cu,B); W.cutdown(W.m0); W.add(cu); W.setb(B); v=W.run()
            if time.time()-last>say: last=time.time(); print('  root %.0fs rounds %d cuts %d in the LP %d bound %.2f'%(time.time()-t0,len(H),len(s.cuts),len(cu),v),flush=True)
            if len(H)>8 and v-H[-6][0]<.02*(s.CUT-v)*.05: break
        B=W.getb(); cu,B=W.purge(cu,B); s.base=sorted(c[2]-W.nw for c in cu if c[2]>=W.nw); print(s.b,'root bound %.2f'%v,'cuts',len(s.cuts),'tight',len(s.base),'%.0fs'%(time.time()-t0),flush=True); return v
def save(p,f): pickle.dump(dict(b=p.b,CUT=p.CUT,cuts=p.cuts,base=p.base),open(f,'wb'))
if __name__=='__main__':
    b,CUT,G,TR=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); p=Pool(b,CUT,G); p.root(TR); save(p,sys.argv[5])
