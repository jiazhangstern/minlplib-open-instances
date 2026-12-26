"""sdptrunc.py name maxblock seconds : chordal SDP relaxation keeping only cliques with at most maxblock buses; larger cliques are replaced by overlapping pieces grown around their own lines.  Still a valid relaxation; bound recomputed from multipliers"""
import sys,time,json,collections; from relax3 import *; from relax3 import relax3
nm,MB,TL=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); t=time.time()
P=read(nm); K=canon2(P); W0=set(K.W); n0=K.n
G=nx.Graph(); G.add_nodes_from(K.bus); G.add_edges_from(K.edges); H=G.copy(); cl=[]
while H:
    v=min(H,key=lambda u:(H.degree(u),u)); N=list(H[v]); cl.append(frozenset(N+[v])); [H.add_edge(a,b) for i,a in enumerate(N) for b in N[i+1:]]; H.remove_node(v)
mx=[]
for c in sorted(cl,key=len,reverse=True):
    if not any(c<=d for d in mx): mx.append(c)
print(nm,'buses',len(G),'lines',G.number_of_edges(),'clique sizes',sorted(collections.Counter(map(len,mx)).items()),'%.0fs'%(time.time()-t),flush=True)
if TL<=0: raise SystemExit
keep=[set(c) for c in mx if len(c)<=MB]; big=[c for c in mx if len(c)>MB]; cov={tuple(sorted(e)) for c in keep for e in G.subgraph(c).edges}
for e in G.edges:                                   # pieces for lines that only sit in big cliques: short cycles through the line
    if tuple(sorted(e)) in cov: continue
    R=G.copy(); R.remove_edge(*e); s=set(e)
    try:
        p=nx.shortest_path(R,*e)
        if len(p)<=MB: s|=set(p)
    except nx.NetworkXNoPath: pass
    while len(s)<MB:
        c=collections.Counter(b for a in s for b in G[a] if b not in s); q=[b for b,k in c.most_common(3) if k>=2]
        if not q: break
        s.add(q[0])
    keep.append(s); cov|={tuple(sorted(x)) for x in G.subgraph(s).edges}
ks=[]
for c in sorted(keep,key=len,reverse=True):
    if not any(c<=d for d in ks): ks.append(c)
# hand the pieces to the same block builder as pf2.sdp
src=inspect.getsource(pf2.sdp); a=src.index('    for c in mx:\n        c=sorted(c)'); exec('def blocks(K,mx):\n'+src[a:]); mc=blocks(K,[frozenset(c) for c in ks]) if MB>2 else soc(K); lo,hi=tighten(K); print('pieces',len(ks),'largest',mc,'psd blocks',len(K.psd),'variables',K.n,'%.0fs'%(time.time()-t),flush=True)
import os
assert not os.path.exists('runs/sdpt_%s_%d%s.pkl'%(nm,MB,os.environ.get('TAG',''))),'result file exists: choose another TAG'
if os.environ.get('REG'):
    import mom2; lo,hi=list(lo),list(hi); mom2.strengthen(K,lo,hi,[set(map(int,q.split(','))) for q in os.environ['REG'].split('/')]); lo,hi=np.array(lo),np.array(hi); relax3=mom2.relax4; check2=mom2.check4; import repair as _rp; _rp.check2=mom2.check4
E_=json.loads(os.environ.get('SET','{}')); OS_=float(os.environ.get('OSC','1')); st,val,y,lam,Zs,xs=relax3(K,lo,hi,verbose='VERB' in os.environ,tl=TL,OPT=E_,OS=OS_); print('settings',E_,OS_); lb0=check2(K,lo,hi,y,lam,Zs); import pickle; pickle.dump((y,lam,Zs,xs),open('runs/sdpt_%s_%d%s.pkl'%(nm,MB,os.environ.get('TAG','')),'wb')); from repair import repair; lb,y=repair(K,lo,hi,y,lam,Zs,xs,log=True); print('before repair',lb0); r=json.load(open('results/%s.json'%nm)); ub=r.get('best_primal')
print('RESULT',nm,'block',MB,st,'solver value %.4f CHECKED %.4f'%(val,lb),'recorded',r.get('new_dual'),'best primal',ub,'gap %.3e'%((ub-lb)/ub) if ub else '','%.0fs'%(time.time()-t),flush=True)
