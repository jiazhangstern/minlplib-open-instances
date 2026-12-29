"""the stored cuts that the end nodes of a finished tree use, in a compact form for the repository.   packcuts.py OUTDIR STAGE DEST [PIECE_MB]
Single precision is enough: the check computes the cut itself from the multipliers, whatever they are.  DEST_00.pkl.xz ...: lists of cuts; DEST_use.npz: for every end node (sorted) the numbers of its cuts"""
import sys; av=sys.argv; import vcut,lzma; from vcut import *
def small(c):
    f=lambda v: np.asarray(v,np.float32); keys=[]; 
    return (int(c['l']),tuple(map(int,c['act'])),f(c['al']),f(c['be']),[(f(lo),f(hi),tuple(Y),f(list(Y.values()))) for lo,hi,Y in c['cells']],tuple(c['cond']))
if __name__=='__main__':
    out,stage,dest=av[1],int(av[2]),av[3]; lim=float(av[4])*1e6 if len(av)>4 else 8e7
    for k,x in enumerate(json.load(open(out+'/targets.json'))): TARGET[k+1]=x
    vtree.TARGET.update(TARGET); front,closed,cnt=read(out,stage); S=sorted(closed+front); HT=hints(out,stage); ST=Store(out+'/cuts'); num={}; use=[]; cuts=[]
    for c in S:
        q=[]
        for g in HT.get(tuple(c),[]):
            g=tuple(g)
            if g not in num: num[g]=len(cuts); cuts.append(small(ST.get(g)))
            q.append(num[g])
        use.append(q)
    n=20000; P=[]
    for k in range(0,len(cuts),n):
        f='%s_%02d.pkl.xz'%(dest,k//n)
        with lzma.open(f,'wb',preset=6) as h: pickle.dump(cuts[k:k+n],h,protocol=4)
        P.append(os.path.getsize(f)); assert P[-1]<9e7
    np.savez_compressed(dest+'_use.npz',ptr=np.cumsum([0]+[len(q) for q in use]),idx=np.concatenate([np.array(q,np.int32) for q in use]),n=n); print('end nodes',len(S),'cuts used',sum(map(len,use)),'different',len(cuts),'files MB',[round(p/1e6,1) for p in P])
