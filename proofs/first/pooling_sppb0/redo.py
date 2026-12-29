"""takes the unfinished original open nodes of the last stage out of its tree file, to be run again; the pieces of every finished node are put into one line (same tree, no ids of pieces left).   redo.py OUTDIR STAGE"""
import json,lzma,pickle,sys,os
out,k=sys.argv[1],int(sys.argv[2]); T=json.load(open(out+'/targets.json'))[k-1]; n=len(pickle.load(lzma.open(out+'/front_%d.pkl.xz'%(k-1)))); g=out+'/tree_%d.jsonl'%k
O={}; kid={}; nxt=n
for x in open(g):
    i,o=json.loads(x); O[i]=o; kid[i]=[]
    for q in o:
        if q!=0 and len(q)==2 and q[0]==1 and q[1]<T: kid[i].append(nxt); nxt+=1
def whole(i):
    """preorder list of the subtree with its pieces put in, None if a piece is missing (no recursion: chains of pieces are long)"""
    res=[]; st=[iter([('id',i)])]; ks=[]
    while st:
        q=next(st[-1],None)
        if q is None: st.pop(); ks and ks.pop(); continue
        if isinstance(q,tuple):
            if q[1] not in O: return None
            st.append(iter(O[q[1]])); ks.append(iter(kid[q[1]])); continue
        if q!=0 and len(q)==2 and q[0]==1 and q[1]<T: st.append(iter([('id',next(ks[-1]))])); ks.append(iter(())); continue
        res.append(q)
    return res
bad=[]; tot=0
with open(g+'.new','w') as f:
    for i in range(n):
        w=whole(i)
        if w is None: bad.append(i); continue
        assert sum(1 if (q==0 or len(q)==2) else -1 for q in w)==1; tot+=len(w); f.write(json.dumps([i,w])+'\n')
os.replace(g+'.new',g); print('nodes of stage',n,'to run again',bad,'entries kept',tot)
