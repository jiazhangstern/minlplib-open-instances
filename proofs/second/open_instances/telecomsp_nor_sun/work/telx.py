"""write network data of telecomsp to work/tel.txt, with assertions on every row"""
import pickle,collections,numpy as np
rows,obj,x,n,vn=pickle.load(open('work/tel.pkl','rb')); K=156; Os=sorted(obj); OS=set(Os)
def arcX(j): return j//K if j<7956 else (51+(j-23970)//K if j>=23970 else None)
def arcY(j): return (j-7956)//K if 7956<=j<23868 else None
def dem(j): return j%K if j<7956 else ((j-23970)%K if j>=23970 else (j-7956)%K)
rev={}
for k,r,l,u in rows['i']:
    assert u==1 and set(r.values())=={1.} and len(r)==4; X=[j for j in r if arcX(j) is not None]; Y=[j for j in r if arcY(j) is not None]; assert len(X)==len(Y)==2 and len({dem(j) for j in r})==1; a,b=[arcX(j) for j in X]; c,d=sorted(arcY(j) for j in Y); rev.setdefault((min(a,b),max(a,b)),set()).add((c,d))
assert len(rev)==51 and all(len(v)==1 for v in rev.values())
# q rows: cap >= sum D x(a) + sum d (x(e)+x(e')) y(a)
xy={}; Dk={}; dk={}; cost={}; seen=set()
for k,bl,ln,u in rows['q']:
    assert u==0 and len(bl)==312; cp=[j for j in ln if j in OS]; assert len(cp)==1 and ln[cp[0]]==-1; lx={arcX(j) for j in ln if j not in OS}; assert len(lx)==1; a=lx.pop(); ya={arcY(max(p,q)) if arcY(max(p,q)) is not None else arcY(min(p,q)) for p,q,c in bl}; assert len(ya)==1; ya=ya.pop(); assert xy.setdefault(a,(ya,cp[0]))==(ya,cp[0]); xe=set(); tmp={}
    for p,q,c in bl:
        i,j=(p,q) if arcX(p) is not None else (q,p); assert dem(i)==dem(j); xe.add(arcX(i)); tmp[dem(i)]=tmp.get(dem(i),0)+c
    for j,c in ln.items():
        if j not in OS: assert Dk.setdefault(dem(j),c)==c
    assert len(xe)==1; seen.add((a,xe.pop()))
    for kk,c in tmp.items(): assert dk.setdefault(kk,c)==c
ES={}; [ES.setdefault(a,set()).add(e) for a,e in seen]; assert len(seen)==102*51 and len(xy)==102 and len({tuple(sorted(v)) for v in ES.values()})==1; ES=sorted(ES[0]); print('failure arcs',ES); print('one per link',len({r for r in rev if len(set(r)&set(ES))==1})); print('D/d ratios',{Dk[k]/dk[k] for k in dk})
# node structure from flow rows of x for one demand; signs give tails/heads
def nodes(kind,k):
    N=[]
    for _,r,c in rows['e']:
        j0=next(iter(r)); ar=arcX if kind=='x' else arcY
        if ar(j0) is None or dem(j0)!=k: continue
        assert all(ar(j) is not None and dem(j)==k for j in r); N.append(({ar(j):v for j,v in r.items()},c))
    return N
T={}; H={}; ref=nodes('x',0); 
def key(N): return [(tuple(sorted(a for a,v in r.items() if v>0)),tuple(sorted(a for a,v in r.items() if v<0))) for r,c in N]
allk=set(); 
for k in range(K): allk|=set(key(nodes('x',k)))
print('distinct x node rows',len(allk)); nd=sorted(allk); assert len(nd)==27
for i,(o,h) in enumerate(nd):
    for a in o: T[a]=i
    for a in h: H[a]=i
assert len(T)==len(H)==102 and all(H[a]==T[b] and T[a]==H[b] for a,b in rev)
xy2={a:xy[a][0] for a in xy}; ykeys={(tuple(sorted(xy2[a] for a in o)),tuple(sorted(xy2[a] for a in h))) for o,h in nd}; src=[];dst=[]
for k in range(K):
    N=nodes('x',k); M=nodes('y',k); assert len(N)==len(M)==26 and set(key(M))<=ykeys; s=[key([q])[0] for q in N if q[1]==1]; assert len(s)==1 and all(q[1] in(0,1) for q in N); s=nd.index(s[0]); mis=[i for i in range(27) if nd[i] not in key(N)]; assert len(mis)==1; src.append(s); dst.append(mis[0]); s2=[key([q])[0] for q in M if q[1]==1]; yk=[(tuple(sorted(xy2[a] for a in o)),tuple(sorted(xy2[a] for a in h))) for o,h in nd]; assert len(s2)==1 and yk.index(s2[0])==s; assert [i for i in range(27) if yk[i] not in key(M)]==mis
lk={}; 
for i,(a,b) in enumerate(sorted(rev)): lk[a]=i; lk[b]=i
with open('work/tel.txt','w') as f:
    f.write('27 102 51 %d\n'%K)
    for a in range(102): f.write('%d %d %d %.10g %d\n'%(T[a],H[a],lk[a],obj[xy[a][1]],int(a in ES)))
    for k in range(K): f.write('%d %d %d %d\n'%(src[k],dst[k],round(Dk[k]*2),round(dk[k]*2)))
    for k in range(K):      # listed solution
        X=[a for a in range(102) if x[(a*K+k) if a<51 else 23970+(a-51)*K+k]>.5]; Y=[a for a in range(102) if x[7956+xy[a][0]*K+k]>.5]; f.write('%d %s %d %s\n'%(len(X),' '.join(map(str,X)),len(Y),' '.join(map(str,Y))))
pickle.dump((xy,lk,T,H,src,dst),open('work/telmap.pkl','wb')); print('ok; bounds',set(range(1)))
