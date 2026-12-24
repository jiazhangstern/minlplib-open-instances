import heapq; from pf2 import *
def bb(nm,mode,tl):
    T=table().set_index('name'); pb=T.primalbound[nm]; P=read(nm); K=canon2(P); (sdp if mode=='sdp' else soc)(K); lo,hi=tighten(K); t0=time.time(); Z=sorted(K.z)
    def ev(l,h):
        st,val,y,lam,Zs,xs=relax2(K,l,h); inf='nfeasible' in st
        if inf: return (INF if check2(K,l,h,y,lam,Zs,feas=True)>0 else -INF),xs
        return check2(K,l,h,y,lam,Zs),xs
    b,xs=ev(lo,hi); H=[(b,0,lo,hi,xs)]; c=1; root=b; done=INF
    while H and time.time()-t0<tl:
        b,_,l,h,xs=heapq.heappop(H); g=(pb-b)/abs(pb)
        if g<=1e-6: heapq.heappush(H,(b,0,l,h,xs)); break
        fr=[(min(xs[z],1-xs[z]),z) for z in Z if l[z]<h[z]]
        if not fr: done=min(done,b); continue          # leaf: relaxation with all switches fixed
        z=max(fr)[1]
        for v in (0,1):
            l2,h2=l.copy(),h.copy(); l2[z]=h2[z]=v; b2,x2=ev(l2,h2); b2=max(b2,b); c+=1
            if b2<INF: heapq.heappush(H,(b2,c,l2,h2,x2))
    lb=min([done]+[a[0] for a in H]); print(nm,mode,'root %.6f'%root,'bound %.6f'%lb,'primal',pb,'gap %.2e'%((pb-lb)/abs(pb)),'nodes',c,'open',len(H),'leaf',done,'%.0fs'%(time.time()-t0),flush=True)
    json.dump(dict(name=nm,mode=mode,root=root,bound=lb,nodes=c),open(f'{ROOT}/runs/tsbb_{nm}.json','w'))
if __name__=='__main__':
    for nm in sys.argv[3:]: bb(nm,sys.argv[1],float(sys.argv[2]))
