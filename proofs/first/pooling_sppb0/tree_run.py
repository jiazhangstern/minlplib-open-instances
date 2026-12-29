"""The tree in stages.  tree_run.py OUTDIR WORKERS TARGET1 TARGET2 ...      (targets rising, the last one is CUT)
OUTDIR/front_<k>.pkl.xz: open nodes after stage k, every one with bound >= TARGETk or closed.  A stage takes the open nodes one by one; a worker searches the subtree depth first until every node of it reaches the target.
Nodes are only the list of their splits, so nothing else is needed to go on.  Progress is written every 5 minutes (part files), a restart goes on from there.
Structure for the proof: OUTDIR/tree_<k>.jsonl: one line per processed open node: [id, preorder list of splits; leaf = 0 closed, 1 open at the target (gets the next free ids in order)]."""
import json,multiprocessing as mp,lzma,signal
from sbb import *
NEAR=float(os.environ.get('NEAR','0'))          # in the last stage a node this close to the cutoff stays as an open end node (kind 2): splitting on gains nothing there
SEP=int(os.environ.get('SEP','1')); SEPO=json.loads(os.environ.get('SEPO','{}'))
OPT=dict(NC=int(os.environ.get('NC','10')),LOOK=int(os.environ.get('LOOK','3')),REL=int(os.environ.get('REL','2')),ITL=200)
def init(b,CUT):
    global W; signal.signal(signal.SIGINT,signal.SIG_IGN); P=build(b,CUT); P=mixes(P,P['cap'],False); P=slim(P,.005) if os.path.exists(HERE+'rowuse_%s.npz'%b) else P; W=BB(P,os.environ.get('KINDS','at'),**OPT); W.rule,W.ep='exp',float(os.environ.get('EP','12')); W.AL=int(os.environ.get('AL','0')); W.KE=float(os.environ.get('KE','0')); W.run(); W.B0=W.getb()
def work(a):
    """depth first below one open node"""
    i,cuts,target,tmax=a; s=W; n0,t0=s.nlp,time.time(); out=[]; stack=[(cuts,None,-1e9)]; nn=0; lo=s.CUT; near=s.CUT-NEAR if NEAR and target>=s.CUT else inf
    while stack:
        cu,B,v0=stack.pop()
        if v0>=s.CUT-1e-9: out.append(0); continue
        if v0>=near: out.append([2,round(float(v0),4)]); lo=min(lo,v0); continue
        if v0>=target or (nn and time.time()-t0>tmax): out.append([1,round(float(v0),4)]); lo=min(lo,v0); continue
        s.cutdown(s.m0); s.add(cu); s.setb(B if B is not None else s.B0); v=max(v0,s.run()); nn+=1
        if v>=s.CUT: out.append(0); continue
        if v>=near: out.append([2,round(float(v),4)]); lo=min(lo,v); continue
        if v>=target: out.append([1,round(float(v),4)]); lo=min(lo,v); continue
        x=np.array(s.H.getSolution().col_value)
        if SEP:
            v,cu,x=s.separate(v,cu,x,**SEPO)
            if v>=s.CUT: out.append(0); continue
            if v>=near: out.append([2,round(float(v),4)]); lo=min(lo,v); continue
            if v>=target: out.append([1,round(float(v),4)]); lo=min(lo,v); continue
        B=s.getb(); r=s.branch(v,cu,B,x)
        if r is None: out.append([2,round(float(v),4)]); continue          # rank one: a true solution below CUT, or numerically so
        z,dv=r; sp_=(z[1],z[2],z[3],float(z[4])); out.append(sp_)
        if SEP: cu,B=s.purge(cu,B)
        for j in (1,0): stack.append((cu+[sp_+((1,-1)[j],)],B,v+dv[j]))          # preorder: first share<=al, then share>=al
    return i,out,nn,s.nlp-n0,time.time()-t0,lo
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
    F=pickle.load(lzma.open(out+'/front_%d.pkl.xz'%k0)) if k0 else [(-1e9,[])]
    with mp.Pool(nw,initializer=init,initargs=(b,CUT)) as po:
        for k in range(k0,len(T)):
            g=out+'/tree_%d.jsonl'%(k+1); t0=time.time(); new=[]; nodes=lps=0; queue=[]; done={}
            # items: ids 0..len(F)-1, unfinished pieces of a worker (time limit) get new ids in this stage
            items={i:f[1] for i,f in enumerate(F)}; nxt=len(F); bound={i:f[0] for i,f in enumerate(F)}
            if os.path.exists(g):
                s_=open(g,'rb').read(); e_=s_.rfind(b'\n')+1
                if e_<len(s_): open(g,'r+b').truncate(e_)          # a line cut off by an interruption
                for l in open(g):
                    try: i,o=json.loads(l)
                    except ValueError: break
                    done[i]=1
                    for t_,v,cu in leaves(items.pop(i),o):
                        if v>=T[k] or t_==2: new.append((v,cu,t_))
                        else: items[nxt]=cu; bound[nxt]=v; nxt+=1
            G_=open(g,'a'); 
            for i in list(items):
                if bound[i]>=T[k]: new.append((bound[i],items.pop(i),1)); G_.write(json.dumps([i,[[1,bound[i]]]])+'\n')
            todo=sorted(items,key=lambda i:bound[i]); print('stage',k+1,'target',T[k],'open nodes',len(F),'to do',len(todo),'already done',len(done),flush=True); run=0; last=time.time(); it=iter(()); pend=[]
            import collections; Q=collections.deque(todo); act=0; res=__import__('queue').SimpleQueue(); err=[]
            while Q or act:
                while Q and act<nw*2: i=Q.popleft(); po.apply_async(work,((i,items[i],T[k],TM),),callback=res.put,error_callback=lambda e: res.put(e)); act+=1
                r=res.get(); act-=1
                if isinstance(r,BaseException): raise r
                i,o,nn,nl,dt,lo=r; nodes+=nn; lps+=nl; G_.write(json.dumps([i,o])+'\n')
                for t_,v,cu in leaves(items.pop(i),o):
                    if v>=T[k] or t_==2:
                        new.append((v,cu,t_))
                        if t_==2 and v<CUT-NEAR: print('RANK ONE POINT',v,flush=True)
                    else: items[nxt]=cu; bound[nxt]=v; Q.append(nxt); nxt+=1
                if time.time()-last>float(os.environ.get('SAY','60')): last=time.time(); G_.flush(); os.fsync(G_.fileno()); print('  %.0fs nodes %d lps %d waiting %d open at the target %d ms/node %.0f'%(time.time()-t0,nodes,lps,len(Q)+act,len(new),1e3*nw*(time.time()-t0)/max(nodes,1)),flush=True)
            G_.close(); F=[(v,cu) for v,cu,t_ in new]; save(out+'/front_%d.pkl.xz'%(k+1),F); print('STAGE',k+1,'done: bound %.2f'%(min([f[0] for f in F]) if F else CUT),'open',len(F),'nodes',nodes,'lps/node %.1f'%(lps/max(nodes,1)),'%.0fs'%(time.time()-t0),flush=True)
            if not F: print('ALL CLOSED: no point below',CUT); break
