"""tight.py INST CUT IN OUT KEEP   solves the root LP with all cuts by the simplex method (cuts added as they are violated), keeps the tight ones and the KEEP newest others"""
from cutpool import *; b,CUT,fi,fo,K=sys.argv[1],float(sys.argv[2]),sys.argv[3],sys.argv[4],int(sys.argv[5]); pp=cutpool.Pool(b,CUT,4) if 'cutpool' in globals() else Pool(b,CUT,4); q=pickle.load(open(fi,'rb')); pp.cuts=q['cuts']
W=BB(addcuts(pp.P0,[(c['k'],c['v'],c['d']) for c in pp.cuts],()),'at'); W.CUT=inf; W.H.setOptionValue('objective_bound',inf); W.H.setOptionValue('simplex_dual_edge_weight_strategy',2); W.H.setOptionValue('simplex_scale_strategy',4); cu=[(-1,2,W.nw+j,0.,0) for j in q['base']]; W.add(cu); t=time.time(); v=W.run(); x=np.array(W.H.getSolution().col_value); print('start %.2f %.0fs'%(v,time.time()-t),flush=True)
for r in range(30):
    v0=v; v,cu,x=W.separate(v,cu,x,viol=.01,most=300,rounds=1,least=0.); B=W.getb(); cu,B=W.purge(cu,B); W.cutdown(W.m0); W.add(cu); W.setb(B); v=W.run(); x=np.array(W.H.getSolution().col_value); print('round',r,'%.3f'%v,'rows',W.nr,flush=True)
    if v-v0<.01: break
B=sorted(c[2]-W.nw for c in cu if c[2]>=W.nw and c[0]==-1); rest=[j for j in range(len(pp.cuts)) if j not in set(B)][-K:]; o=B+rest; pickle.dump(dict(q,cuts=[pp.cuts[j] for j in o],base=list(range(len(B)))),open(fo,'wb')); print(b,'root %.4f'%v,'tight',len(B),'kept',len(o))
