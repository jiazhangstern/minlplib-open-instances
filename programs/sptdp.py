import sys,subprocess,time,collections; from mcut import *
def solve(nm):
    P=read(nm); q,s=qubo(P); I=sorted(P.int); W,c0,n=graph(q,I); assert all(abs(w-round(w))<1e-12 for w in W.values()); A=collections.defaultdict(dict)
    for (i,j),w in W.items(): A[i][j]=A[j][i]=int(round(w))
    iso=[v for v in range(n) if v not in A]; V=sorted(A); d2=[v for v in V if len(A[v])==2]; need=len(d2)//2
    # layer 1: grow from one degree-2 node through the neighbours' degree-2 nodes; then peel layer by layer
    dist={d2[0]:0}; Q=collections.deque([d2[0]])
    while Q:
        u=Q.popleft()
        for w_ in A[u]:
            if w_ not in dist: dist[w_]=dist[u]+1; Q.append(w_)
    L1=set(sorted(d2,key=lambda v:dist[v])[:need]); print('   first-round distances',sorted({dist[v] for v in L1}),'last-round',sorted({dist[v] for v in d2 if v not in L1}))      # the check below (all layers equal, edges only between neighbours) confirms the choice
    lay=[L1]; seen=set(L1)
    while True:
        nx_={b for a in lay[-1] for b in A[a]}-seen
        if not nx_: break
        lay.append(nx_); seen|=nx_
    pos={v:k for k,l in enumerate(lay) for v in l}; bad=sum(abs(pos[i]-pos[j])!=1 for (i,j) in W); 
    # greedy frontier order: next node inside the current layer sequence that closes the most old nodes
    left={v:len(A[v]) for v in V}; front=[]; ops=[]; slots={}; free=[]; mx=0; todo=[set(l) for l in lay]; proc=set(); top=0
    for l in todo:
        l=set(l)
        while l:
            def key(v): cl=sum(1 for u in A[v] if u in proc and left[u]==1); tch=sum(1 for u in A[v] if u in proc and left[u]<len(A[u])); return (-cl,-tch,v)
            v=min(l,key=key); l.discard(v); proc.add(v)
            if free: s_=free.pop()
            else: s_=top; top+=1
            slots[v]=s_; e=[(slots[u],A[v][u],u) for u in A[v] if u in proc and u!=v]; assert all(u in slots for _,_,u in e); ops.append('I %d %d '%(s_,len(e))+' '.join('%d %d'%(a,b) for a,b,_ in e))
            for _,_,u in e:
                left[u]-=1; left[v]-=1
            for u in [u for _,_,u in e]+[v]:
                if left[u]==0: ops.append('F %d'%slots[u]); free.append(slots.pop(u))
    assert not slots and len(proc)==len(V); bound=sum(abs(w) for w in W.values()); assert bound<32000; f='runs/sptdp_%s.txt'%nm; open(f,'w').write('%d %d\n'%(top,len(ops))+'\n'.join(ops)+'\n')
    print(nm,'nodes',n,'isolated',len(iso),'layers',len(lay),'sizes',set(map(len,lay)),'edges not between neighbouring layers',bad,'slots',top,flush=True); assert top<=len(d2)//2+4 and bad==0 and len(set(map(len,lay)))==1,'layering'; t=time.time(); o=subprocess.run(['./sptdp',f],capture_output=True,text=True).stdout.strip(); cut=int(o.split()[1]); val=c0+cut
    X=max([solx(P,d) for d in readsol(nm).values()],key=lambda z:objective(P,z)); print('  ',o,'| exact maximum',val,'listed',objective(P,X),'%.0fs'%(time.time()-t),flush=True); return val,objective(P,X)
if __name__=='__main__':
    for a in sys.argv[1:]: solve('sporttournament'+a)
