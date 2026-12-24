"""gams03: 20 groups, group b seated whole at one of 20 tables with x_b in Z^5, lo<=x_b<=hi, sum of sizes at table g <= cap_g; objective = sum_b q_b(x_b) + sum over 6 group pairs x_b' C x_b' (forest).
Value tables over size tuples per tree component by exact DP (integers), then a MILP over (size tuple, table) columns."""
import sys,json,itertools,time,numpy as np,highspy; from collections import defaultdict; from nl import *; from ledger import rec; import networkx as nx
P=read('gams03'); B=20;A=5; ix=lambda b,g,a:100*b+5*g+a; R=[{j:c for j,c in r.items() if c} for r in P.J]; lo=np.zeros((B,A),int);hi=np.zeros((B,A),int); cap=np.zeros(B,int); capy={}
for k,r in enumerate(R):
    y=[j for j in r if j>=2000]
    if y:
        if r[y[0]]<0: capy[y[0]-2000]=-r[y[0]]
    elif len(r)==20:
        j=min(r); b,a=j//100,j%5
        if P.cl[k]>-np.inf: lo[b,a]=P.cl[k]
        else: hi[b,a]=P.cu[k]
    else: cap[min(r)//5]=P.cu[k]
assert all(capy[20*b+g]==cap[g] for b in range(B) for g in range(B)); J=json.load(open('runs/gams03.json')); lin=np.zeros((B,A),int); 
for b,a,c in J['lin']: lin[b,a]=c
inn=np.zeros((B,A,A),int)
for b,L in J['inn'].items():
    for i,j,c in L: inn[int(b),i,j]+=c
W={}
for b,b2,L in J['W']: M=np.zeros((A,A),int); [M.__setitem__((i,j),c) for i,j,c in L]; W[b,b2]=M
# the reduced objective equals the model objective on random points (values depend only on group totals)
rng=np.random.default_rng(0); q=lambda b,X:X@lin[b]+np.einsum('ni,ij,nj->n',X,inn[b],X)
for _ in range(20):
    x=np.zeros(P.n); [x.__setitem__(slice(ix(b,g,0),ix(b,g,0)+5),rng.integers(0,8,5)) for b in range(B) for g in [rng.integers(20)]]; T=x[:2000].reshape(20,20,5).sum(1).astype(int); v=sum(int(q(b,T[b:b+1])[0]) for b in range(B))+sum(int(T[b]@M@T[c]) for (b,c),M in W.items()); assert abs(v-objective(P,x))<1e-6,(v,objective(P,x))
cm=int(cap.max()); V=[]
for b in range(B): X=np.array(list(itertools.product(*[range(l,h+1) for l,h in zip(lo[b],hi[b])]))); X=X[X.sum(1)<=cm]; V.append(X)
print('vectors per group',[len(v) for v in V],'pairs',list(W),flush=True); S=[v.sum(1) for v in V]; Q=[q(b,V[b]) for b in range(B)]; G=nx.Graph(list(W)); G.add_nodes_from(range(B)); NEG=-10**6
def table(b,parent):
    """rows: vector of parent (or single row), axes: sizes of b and its subtree (sorted list of nodes)"""
    ch=[c for c in G[b] if c!=parent]; T=Q[b].astype(np.int64)[:,None]; nodes=[]; shape=[]
    for c in ch:
        t,nd,sh=table(c,b); T=(T[:,:,None]+t[:,None,:]).reshape(len(V[b]),-1); nodes+=nd; shape+=sh
    if parent is None: out=np.full((1,cm+1,T.shape[1]),NEG,np.int64); [np.maximum.at(out[0],S[b],T)]; return out.reshape(1,-1),[b]+nodes,[cm+1]+shape
    M=W[(b,parent)].T if (b,parent) in W else W[parent,b]; X=V[parent]@M@V[b].T; out=np.full((len(V[parent]),cm+1,T.shape[1]),NEG,np.int64); o=np.argsort(S[b],kind='stable'); sz=S[b][o]
    for s_ in np.unique(sz): sel=o[sz==s_]; out[:,s_,:]=(X[:,sel][:,:,None]+T[sel][None,:,:]).max(1) if len(sel)*len(V[parent])*T.shape[1]<3e8 else np.stack([(X[i,sel][:,None]+T[sel]).max(0) for i in range(len(V[parent]))])
    return out.reshape(len(V[parent]),-1),[b]+nodes,[cm+1]+shape
cols=[]
for comp in nx.connected_components(G):
    t0=time.time(); root=min(comp,key=lambda b:(-G.degree(b),len(V[b]))); t,nd,sh=table(root,None); t=t.reshape(sh); m=t.copy(); keep=t>NEG//2           # keep only tuples strictly better than every smaller tuple
    pm=t.copy()
    for ax in range(len(sh)): pm=np.maximum.accumulate(pm,axis=ax)
    for ax in range(len(sh)): sl=[slice(None)]*len(sh); s2=list(sl); sl[ax]=slice(1,None); s2[ax]=slice(None,-1); keep[tuple(sl)]&=t[tuple(sl)]>pm[tuple(s2)]
    I=np.argwhere(keep); vals=t[keep]; cols.append((nd,I,vals)); print('component',nd,'tuples kept',len(I),'best',vals.max(),'%.1fs'%(time.time()-t0),flush=True)
ub=int(objective(P,max([solx(P,z) for z in readsol('gams03').values()],key=lambda x:objective(P,x)))); types=sorted(set(cap.tolist())); 
H=highspy.Highs(); H.setOptionValue('log_to_console',False); H.setOptionValue('log_file','runs/gams03.hlog'); H.setOptionValue('threads',int(sys.argv[2])); H.setOptionValue('time_limit',float(sys.argv[1])); H.setOptionValue('mip_rel_gap',0.); H.setOptionValue('mip_abs_gap',.5); inf=highspy.kHighsInf
# tables with one group: count per capacity type; a "shared table" can hold several groups. w[b,s,g] group b with size s at table g
n=0; obj=[]; yb=defaultdict(list); compc=[]
for nd,I,v in cols:
    ids=[]
    for row,val in zip(I,v): H.addCol(-float(val),0.,1.,0,[],[]); ids.append(n); [yb[b,int(s_)].append(n) for b,s_ in zip(nd,row)]; n+=1
    compc.append(ids)
nlam=n; w={}
for (b,s_) in sorted(yb):
    if s_==0: continue
    for g in range(B):
        if s_<=cap[g]: H.addCol(0.,0.,1.,0,[],[]); w[b,s_,g]=n; n+=1
for i in range(n): H.changeColIntegrality(i,highspy.HighsVarType.kInteger)
for ids in compc: H.addRow(1.,1.,len(ids),ids,[1.]*len(ids))
for (b,s_),L in yb.items():
    if s_==0: continue
    r=[w[b,s_,g] for g in range(B) if (b,s_,g) in w]; H.addRow(0.,0.,len(L)+len(r),L+r,[1.]*len(L)+[-1.]*len(r))
for g in range(B): r=[(w[k],float(k[1])) for k in w if k[2]==g]; H.addRow(-inf,float(cap[g]),len(r),[a for a,_ in r],[c for _,c in r])
print('MILP columns',nlam,n-nlam,'listed',ub,flush=True); t0=time.time(); H.run(); inf_=H.getInfo(); print(H.modelStatusToString(H.getModelStatus()),'bound',-inf_.mip_dual_bound,'value',-inf_.objective_function_value,'nodes',inf_.mip_node_count,'%.0fs'%(time.time()-t0),flush=True)
b_=float(np.floor(-inf_.mip_dual_bound+1e-6)); 
if b_<=12831 and b_>=ub: X=np.round(np.array(max([solx(P,z) for z in readsol('gams03').values()],key=lambda x:objective(P,x)))); r=rec('gams03',b_,'numeric','exact integer DP value tables per tree component of groups, then MILP over size tuples and tables (HiGHS), integral objective',x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
sol=np.array(H.getSolution().col_value); print('sizes/tables',[(b,s_,int(cap[g])) for (b,s_,g),i in w.items() if sol[i]>.5])
# rebuild the optimal seating and evaluate it in the original model
pick={b:(s_,g) for (b,s_,g),i in w.items() if sol[i]>.5}; size={b:pick[b][0] if b in pick else 0 for b in range(B)}; best={}
def down(b,parent):              # table restricted to the chosen sizes: value per vector of b with |x_b|=size, plus argmax children
    idx=np.nonzero(S[b]==size[b])[0]; T=Q[b][idx].astype(np.int64); arg={}
    for c in [c for c in G[b] if c!=parent]:
        ic,Tc,ac=down(c,b); M=W[(b,c)] if (b,c) in W else W[c,b].T; Y=V[b][idx]@M@V[c][ic].T+Tc[None,:]; k=Y.argmax(1); T=T+Y.max(1); arg[c]=(ic,k,ac)
    return idx,T,arg
def setx(b,i,idx,arg): best[b]=V[b][idx[i]]; [setx(c,k[i],ic,ac) for c,(ic,k,ac) in arg.items()]
for nd,_,_ in cols: idx,T,arg=down(nd[0],None); setx(nd[0],int(T.argmax()),idx,arg)
x=np.zeros(P.n)
for b in range(B):
    g=pick[b][1]; x[ix(b,g,0):ix(b,g,0)+5]=best[b]; x[2000+20*b+g]=1
print('rebuilt: objective',objective(P,x),'violation',violation(P,x),'integral',bool((x==np.round(x)).all()))
if violation(P,x)==0: r=rec('gams03',b_,'numeric','exact integer DP value tables per tree component of groups, then MILP over size tuples and tables (HiGHS), integral objective',x=list(x),optimal=objective(P,x)==b_); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
