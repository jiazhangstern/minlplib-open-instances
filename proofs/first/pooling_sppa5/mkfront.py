"""Writes front_K.pkl.xz (open nodes after stage K, the starting point of tree_run.py) again from the tree files.     mkfront.py OUTDIR STAGE"""
import sys,os,json
from tree_run import leaves,save
if __name__=='__main__':
    out,K=sys.argv[1],int(sys.argv[2]); T=json.load(open(out+'/targets.json')); F=[(-1e9,[])]
    for k in range(K):
        items={i:f[1] for i,f in enumerate(F)}; nxt=len(F); new=[]
        for l in open(out+'/tree_%d.jsonl'%(k+1)):
            i,o=json.loads(l)
            for t_,v,cu in leaves(items.pop(i),o):
                if v>=T[k] or t_==2: new.append((v,cu))
                else: items[nxt]=cu; nxt+=1
        assert not items,'stage %d is not finished'%(k+1); F=new; print('stage',k+1,'open',len(F),flush=True)
        f=out+'/front_%d.pkl.xz'%(k+1)
        if not os.path.exists(f): save(f,F)
