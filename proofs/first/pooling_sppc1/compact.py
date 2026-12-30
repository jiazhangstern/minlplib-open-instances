from net import *
"""compact data: I sources, L pools, J terminals; arcs il, lj, ij; costs c_i, -r_j or c_ij; coefficient a[r][i] of quality row r of terminal j"""
def compact(b='b5'):
    f=S+'cmp_%s.pkl'%b
    if os.path.exists(f): return pickle.load(open(f,'rb'))
    N=get(b); A=N.A.tocsr(); nw=N.nw; n=nw+len(N.Z); src=np.full(n,-1); ter=np.full(n,-1); su=[]; tu=[]; pc=np.zeros(N.L); Qr=[]
    ones=[k for k in range(A.shape[0]) if (A.data[A.indptr[k]:A.indptr[k+1]]==1).all()]
    for k in ones:
        j=A.indices[A.indptr[k]:A.indptr[k+1]]; P=j[j<nw]; l=set(N.py[N.yi[P]])
        if len(l)==1 and len(j)==(N.py[N.yi]==list(l)[0]).sum() and len(j)==len(P) and pc[list(l)[0]]==0: pc[list(l)[0]]=N.u[k]; continue       # all paths of one pool
        # source row: one q arc per pool; terminal row: one y arc per pool
        if len(set(N.qi[P]))==len(l): src[j]=len(su); su.append(N.u[k])
        else: assert len(set(N.yi[P]))==len(l); ter[j]=len(tu); tu.append(N.u[k])
    assert (src>=0).all() and (ter>=0).all()
    for k in range(A.shape[0]):
        if k in set(ones): continue
        a=A.data[A.indptr[k]:A.indptr[k+1]]; j=A.indices[A.indptr[k]:A.indptr[k+1]]; t=set(ter[j]); assert len(t)==1; r=np.full(len(su),np.nan)
        for c,i in zip(a,src[j]):
            assert np.isnan(r[i]) or abs(r[i]-c)<1e-12; r[i]=c
        # columns of the terminal not in the row have coefficient 0
        J=np.where(ter==list(t)[0])[0]; Jm=set(j); 
        for q in J:
            if q not in Jm: assert np.isnan(r[src[q]]) or r[src[q]]==0; r[src[q]]=0.
        Qr.append((list(t)[0],r))
    C=np.full((len(su),len(tu)),np.nan)
    for q in range(n):
        i,t=src[q],ter[q]; assert np.isnan(C[i,t]) or abs(C[i,t]-N.c[q])<1e-9; C[i,t]=N.c[q]
    aq=[None]*len(N.Q); ay=[None]*len(N.Y)
    for w in range(nw): aq[N.qi[w]]=(int(src[w]),int(N.pl[N.qi[w]])); ay[N.yi[w]]=(int(N.py[N.yi[w]]),int(ter[w]))
    D=dict(b=b,su=np.array(su),tu=np.array(tu),pc=pc,Qr=Qr,C=C,aq=aq,ay=ay,az=[(int(src[k]),int(ter[k])) for k in range(nw,n)],src=src,ter=ter)
    pickle.dump(D,open(f,'wb')); return D
if __name__=='__main__':
    D=compact(); C=D['C']; print('supply',D['su'].sum(),'demand',D['tu'].sum(),'pool cap',D['pc'].sum(),'rows',len(D['Qr']))
    M=np.where(np.isnan(C),0,C); 
    # cost = c_i - r_j ?
    i0=0; ok=~np.isnan(C); 
    import itertools
    r=np.linalg.lstsq(np.array([[1.*(a==i) for a in range(C.shape[0])]+[1.*(b==t) for b in range(C.shape[1])] for i,t in zip(*np.where(ok))]),C[ok],rcond=None); print('additive cost residual',abs(C[ok]-(r[0][:C.shape[0]][:,None]+r[0][C.shape[0]:][None,:])[ok]).max())
    # rows of terminals: are they  +-(q_i - u)?
    by={}
    for t,r in D['Qr']: by.setdefault(t,[]).append(r)
    print({t:len(v) for t,v in by.items()}); a=by[0]; 
    for k in range(4): print(np.round(a[k][:12],3).tolist())
    for k in range(4): print(np.round(by[1][k][:12],3).tolist())
