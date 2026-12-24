"""acopf5.py name maxblock seconds : acopf relaxation (builder of acopf3) with semidefinite blocks on overlapping network pieces of at most maxblock buses; bound recomputed from multipliers"""
import sys,time,json,os,collections,inspect; from acopf3 import *; import acopf3,pf2; from relax3 import relax3
def pieces(K,MB):
    G=nx.Graph(); G.add_nodes_from(K.bus); G.add_edges_from(K.edges); H=G.copy(); cl=[]; import heapq; hp=[(d,str(v),v) for v,d in H.degree]; heapq.heapify(hp)
    while hp:
        d,_,v=heapq.heappop(hp)
        if v not in H or H.degree(v)!=d: continue
        N=list(H[v]); cl.append(frozenset(N+[v])); [H.add_edge(a,b) for i,a in enumerate(N) for b in N[i+1:]]; H.remove_node(v)
        for a in N: heapq.heappush(hp,(H.degree(a),str(a),a))
    def maximal(L):
        at=collections.defaultdict(list); out=[]
        for c in sorted(L,key=len,reverse=True):
            v=min(c,key=lambda u:len(at[u]))
            if any(c<=out[k] for k in at[v]): continue
            for u in c: at[u].append(len(out))
            out.append(frozenset(c))
        return out
    mx=maximal(cl); keep=[c for c in mx if len(c)<=MB]; cov={frozenset(e) for c in keep for e in G.subgraph(c).edges}; big=0
    for e in G.edges:
        if frozenset(e) in cov: continue
        R=G.copy(as_view=False) if len(G)<3000 else None; s=set(e); big+=1; a,b=e; dist={a:None}; q=collections.deque([a])          # shortest cycle through the line
        while q and b not in dist:
            u=q.popleft()
            for w in G[u]:
                if w not in dist and not (u==a and w==b): dist[w]=u; q.append(w)
        if b in dist:
            p=[b]
            while dist[p[-1]] is not None: p.append(dist[p[-1]])
            if len(p)<=MB: s|=set(p)
        while len(s)<MB:
            c=collections.Counter(b for a in s for b in G[a] if b not in s); q2=[b for b,k in c.most_common(3) if k>=2]
            if not q2: break
            s.add(q2[0])
        keep.append(frozenset(s)); cov|={frozenset(x) for x in G.subgraph(s).edges}
    return maximal(keep),collections.Counter(map(len,mx)),big
_s=inspect.getsource(pf2.sdp); exec('def blocks(K,mx):\n'+_s[_s.index('    for c in mx:\n        c=sorted(c)'):])
if __name__=='__main__':
    nm,MB,TL=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); t0=time.time(); P,K,volt,own,bus,iE=build(nm); ks,cnt,big=pieces(K,MB); print(nm,'buses',len(K.bus),'pieces',len(ks),'grown',big,'cliques above the limit',sum(v for k,v in cnt.items() if k>MB),'largest',max(cnt),'%.0fs'%(time.time()-t0),flush=True)
    acopf3.sdp=lambda K:blocks(K,ks); lo,hi,mc=finish(P,K,volt,'sdp'); 
    if os.environ.get('LOSS'):
        # second-order constraints on small bus sets around the lines that lose rank in an earlier solution. LOSS=file,threshold,max bus-set size
        import mom2,pickle,repair as _rp; f_,th_,ms_=os.environ['LOSS'].split(','); xo=pickle.load(open(f_,'rb'))[3]; lo,hi=list(lo),list(hi); G_=nx.Graph(); G_.add_edges_from(K.edges); regs=mom2.pick(K,xo,G_,float(th_),int(ms_)); Y_,one_=mom2.strengthen(K,lo,hi,regs,only={v for v in range(P.n) if math.isfinite(P.lb[v]) and math.isfinite(P.ub[v])}); lo,hi=np.array(lo),np.array(hi); relax3=mom2.relax4; check2=mom2.check4; _rp.check2=mom2.check4
        if TL<=0: raise SystemExit
    E_=json.loads(os.environ.get('SET','{}')); OS_=float(os.environ.get('OSC','1'))
    st,val,y,lam,Zs,xs=relax3(K,lo,hi,tl=TL,verbose='VERB' in os.environ,OPT=E_,OS=OS_); lb0=check2(K,lo,hi,y,lam,Zs); import pickle; pickle.dump((y,lam,Zs,xs),open('runs/acopf5_%s_%d%s.pkl'%(nm,MB,os.environ.get('TAG','')),'wb')); from repair import repair; lb,y=repair(K,lo,hi,y,lam,Zs,xs,log=True); print('before repair',lb0); r=json.load(open('results/%s.json'%nm)); ub=r['best_primal']; print('RESULT',nm,'block',MB,E_,OS_,st,'value %.4f CHECKED %.4f recorded %s primal %s gap %.3e %.0fs'%(val,lb,r['new_dual'],ub,(ub-lb)/ub,time.time()-t0),flush=True)
