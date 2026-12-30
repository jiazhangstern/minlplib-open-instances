"""The tree in stages.  tree_run.py OUTDIR WORKERS TARGET1 TARGET2 ...      (targets rising, the last one is CUT)
OUTDIR/front_<k>.pkl.xz: open nodes after stage k, every one with bound >= TARGETk or closed.  A stage takes the open nodes one by one; a worker searches the subtree depth first until every node of it reaches the target.
Nodes are only the list of their splits, so nothing else is needed to go on.  Progress is written every 5 minutes (part files), a restart goes on from there.
Structure for the proof: OUTDIR/tree_<k>.jsonl: one line per processed open node: [id, preorder list of splits; leaf = 0 closed, 1 open at the target (gets the next free ids in order)]."""
import json,multiprocessing as mp,lzma,signal
from bbc import *
NEAR=float(os.environ.get('NEAR','0'))          # in the last stage a node this close to the cutoff stays as an open end node (kind 2): splitting on gains nothing there
GROW=None
SEP=int(os.environ.get('SEP','1')); SEPO=json.loads(os.environ.get('SEPO','{}'))
OPT=dict(NC=int(os.environ.get('NC','10')),LOOK=int(os.environ.get('LOOK','3')),REL=int(os.environ.get('REL','2')),ITL=200)
def make(b,CUT):
    """the worker's branch and bound; POOL: cuts made at the root (file of cutpool.py)"""
    pp=cutpool.Pool(b,CUT,24); q=pickle.load(open(os.environ['POOL'],'rb')); pp.cuts=q['cuts']; pp.base=q['base']; o={k:float(v) if '.' in v else int(v) for k,v in (z.split('=') for z in os.environ.get('CUTO','').split(',') if z)}; W=BC(pp,**{**{k:OPT[k] for k in ('NC','LOOK','REL','ITL')},**o}); W.ep=float(os.environ.get('EP','200')); W.KE=float(os.environ.get('KE','.15')); W.GOALT=float(os.environ['GOALT']) if 'GOALT' in os.environ else None; W.UNIT=float(os.environ.get('UNIT','150')); W.run(); W.B0=W.getb(); return W
def init(b,CUT):
    global W; signal.signal(signal.SIGINT,signal.SIG_IGN); W=make(b,CUT); W.STORE=os.environ.get('STORE')
def work(a):
    """depth first below one open node"""
    i,cuts,target,tmax,G0=a; s=W; s.forget(); n0,t0=s.nlp,time.time(); out=[]; GL=[]; stack=[(cuts+(s.get(G0) if G0 else []),None,-1e9)];
    def leaf(kind,v,cu,lp):
        if s.STORE is None: GL.append([])
        else: GL.append(s.out(s.purge(cu,s.getb())[0] if lp else cu))
        out.append([kind,round(float(v),4)])
    def closed(cu,lp):
        """end node above the cutoff; its cuts are kept for the check"""
        out.append(0)
        if s.STORE is None: return
        if lp:
            try: cu=s.purge(cu,s.getb())[0]
            except Exception: pass
        G0L.append(s.out(cu))
    G0L=[]; nn=0; lo=s.CUT; near=s.CUT-NEAR if NEAR and target>=s.CUT else inf
    while stack:
        cu,B,v0=stack.pop()
        if v0>=s.CUT-1e-9: closed(cu,0); continue
        if v0>=near: leaf(2,v0,cu,0); lo=min(lo,v0); continue
        if v0>=target or (nn and time.time()-t0>tmax): leaf(1,v0,cu,0); lo=min(lo,v0); continue
        s.cutdown(s.m0); s.add(cu); s.setb(B if B is not None else s.B0); v=max(v0,s.run()); nn+=1
        if v<s.CUT and B is not None: cu,B=s.purge(cu,s.getb()); s.cutdown(s.m0); s.add(cu); s.setb(B); s.run()
        if v>=s.CUT: closed(cu,1); continue
        if v>=near: leaf(2,v,cu,1); lo=min(lo,v); continue
        if v>=target: leaf(1,v,cu,1); lo=min(lo,v); continue
        x=np.array(s.H.getSolution().col_value)
        v,cu,x=s.cutloop(v,cu,x)
        if v>=s.CUT: closed(cu,1); continue
        if v>=near: leaf(2,v,cu,1); lo=min(lo,v); continue
        if v>=target: leaf(1,v,cu,1); lo=min(lo,v); continue
        B=s.getb(); r=s.branch2(v,cu,B,x)
        if r is None: leaf(2,v,cu,1); continue          # rank one: a true solution below CUT, or numerically so
        z,dv,KB=r; sp_=(z[1],z[2],z[3],float(z[4])); out.append(sp_)
        for j in (1,0): stack.append((cu+[sp_+((1,-1)[j],)],KB[j],v+dv[j]))          # preorder: first share<=al, then share>=al
    return i,out,nn,s.nlp-n0,time.time()-t0,lo,GL,G0L
def leaves(cuts,out):
    """open leaves of a preorder list, with their splits"""
    res=[]; st=[cuts]
    for q in out:
        cu=st.pop()
        if q==0: continue
        if isinstance(q[0],int) and len(q)==2: res.append((q[0],q[1],cu)); continue
        sp_=tuple(q); st.append(cu+[sp_+(-1,)]); st.append(cu+[sp_+(1,)])
    assert not st; return res
def save(f,o): 
    with lzma.open(f+'.tmp','wb',preset=1) as g: pickle.dump(o,g,protocol=4)
    os.replace(f+'.tmp',f)
if __name__=='__main__':
    out,nw,T=sys.argv[1],int(sys.argv[2]),[float(x) for x in sys.argv[3:]]; b=os.environ.get('INST','a5'); CUT=float(os.environ['CUT']); os.makedirs(out,exist_ok=True); k0=0; TM=float(os.environ.get('TMAX','60'))
    while os.path.exists(out+'/front_%d.pkl.xz'%(k0+1)): k0+=1
    F=pickle.load(lzma.open(out+'/front_%d.pkl.xz'%k0)) if k0 else [(-1e9,[])]; ST=out+'/cuts'; os.makedirs(ST,exist_ok=True); os.environ['STORE']=ST
    with mp.Pool(nw,initializer=init,initargs=(b,CUT)) as po:
        for k in range(k0,len(T)):
            g=out+'/tree_%d.jsonl'%(k+1); t0=time.time(); new=[]; nodes=lps=0; queue=[]; done={}
            # items: ids 0..len(F)-1, unfinished pieces of a worker (time limit) get new ids in this stage
            items={i:f[1] for i,f in enumerate(F)}; GC={i:(f[2] if len(f)>2 else []) for i,f in enumerate(F)}; lc=out+'/lc_%d.jsonl'%(k+1); LC={}
            if os.path.exists(lc):
                for l in open(lc):
                    try: z=json.loads(l); LC[z[0]]=z[1]
                    except ValueError: break
                s_=open(lc,'rb').read(); open(lc,'r+b').truncate(s_.rfind(b'\n')+1)
            nxt=len(F); bound={i:f[0] for i,f in enumerate(F)}
            if os.path.exists(g):
                s_=open(g,'rb').read(); e_=s_.rfind(b'\n')+1
                if e_<len(s_): open(g,'r+b').truncate(e_)          # a line cut off by an interruption
                for l in open(g):
                    try: i,o=json.loads(l)
                    except ValueError: break
                    done[i]=1
                    g0=GC.pop(i,[])
                    for z_,(t_,v,cu) in enumerate(leaves(items.pop(i),o)):
                        g_=LC[i][z_] if i in LC else g0
                        if v>=T[k] or t_==2: new.append((v,cu,t_,g_))
                        else: items[nxt]=cu; bound[nxt]=v; GC[nxt]=g_; nxt+=1
            G_=open(g,'a'); H_=open(lc,'a')
            for i in list(items):
                if bound[i]>=T[k]: new.append((bound[i],items.pop(i),1,GC.pop(i,[]))); H_.write(json.dumps([i,[new[-1][3]]])+'\n'); G_.write(json.dumps([i,[[1,bound[i]]]])+'\n')
            todo=sorted(items,key=lambda i:bound[i]); print('stage',k+1,'target',T[k],'open nodes',len(F),'to do',len(todo),'already done',len(done),flush=True); run=0; last=time.time(); it=iter(()); pend=[]
            import collections; Q=collections.deque(todo); act=0; res=__import__('queue').SimpleQueue(); err=[]
            while Q or act:
                while Q and act<nw*2: i=Q.popleft(); po.apply_async(work,((i,items[i],T[k],TM,GC.get(i,[])),),callback=res.put,error_callback=lambda e: res.put(e)); act+=1
                r=res.get(); act-=1
                if isinstance(r,BaseException): raise r
                i,o,nn,nl,dt,lo,gl,gc=r; nodes+=nn; lps+=nl; GC.pop(i,None); H_.write(json.dumps([i,gl,gc])+'\n'); H_.flush(); G_.write(json.dumps([i,o])+'\n')
                for z_,(t_,v,cu) in enumerate(leaves(items.pop(i),o)):
                    if v>=T[k] or t_==2:
                        new.append((v,cu,t_,gl[z_]))
                        if t_==2 and v<CUT-NEAR: print('RANK ONE POINT',v,flush=True)
                    else: items[nxt]=cu; bound[nxt]=v; GC[nxt]=gl[z_]; Q.append(nxt); nxt+=1
                if time.time()-last>float(os.environ.get('SAY','60')): last=time.time(); G_.flush(); os.fsync(G_.fileno()); print('  %.0fs nodes %d lps %d waiting %d open at the target %d ms/node %.0f'%(time.time()-t0,nodes,lps,len(Q)+act,len(new),1e3*nw*(time.time()-t0)/max(nodes,1)),flush=True)
            G_.close(); H_.close(); F=[(v,cu,g_) for v,cu,t_,g_ in new]; save(out+'/front_%d.pkl.xz'%(k+1),F); print('STAGE',k+1,'done: bound %.2f'%(min([f[0] for f in F]) if F else CUT),'open',len(F),'nodes',nodes,'lps/node %.1f'%(lps/max(nodes,1)),'%.0fs'%(time.time()-t0),flush=True)
            if not F: print('ALL CLOSED: no point below',CUT); break
