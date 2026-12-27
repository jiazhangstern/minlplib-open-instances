"""cm.py SECONDS SEED THREADS E...: HiGHS: flow model + lot counters + component envelopes for the tanks E, the only ones that deliver.  Flows from other tanks into E carry a free mixture; flows from E to other tanks are summed per period.
   Upper bound for the class 'only tanks of E deliver'."""
from lots import *
def comps(E,R,seg=None):
    rows,ix2,lb,ub,cost,it,info=R; rows=list(rows); L_=[lb];U_=[ub]; n=len(ub); nl=[];nu=[]; ns=len(q); cs=list(range(ns)); ix2=dict(ix2)
    def var(name,l,u): ix2[name]=n+len(nl); nl.append(l); nu.append(u); return name
    act=[r for r in order if ti[root(r[0])[0]] in E]; a_={r[0] for r in act}
    for z,L,c0,It,up,init,C in act:
        for i in cs: var(('p',z,i),0.,1.)
        rows.append((1.,{('p',z,i):1. for i in cs},1.))
    def flow(name,fl,z,u):       # component flow of the sum of the flows fl leaving state z (z None: free mixture)
        for i in cs: var((name,i),0.,u)
        d={(name,i):1. for i in cs}; 
        for f in fl: d[f]=-1.
        rows.append((0.,d,0.))
        if z is not None:
            for i in cs:
                rows.append((-1e30,{(name,i):1.,('p',z,i):-u},0.)); d={(name,i):1.,('p',z,i):-u}
                for f in fl: d[f]=-1.
                rows.append((-u,d,1e30))
    for z,L,c0,It,up,init,C in act: flow(('I',It),[It],z,2.0)
    Iv_={r[3] for r in g.nodes}; bal=[]
    for z,L,c0,It,up,init,C in act:
        e=[{(('I',It),i):1.} for i in cs]; rhs=[c0 if init and g.ci[init]==i else 0. for i in cs]; oth_={}; rin=[]
        for f,(k,v) in up.items():
            if ub[ix[f]]==0: continue
            if k=='const':
                i=g.ci[v]; e[i][f]=e[i].get(f,0.)+L[f]
            elif f in Iv_:
                for i in cs: e[i][(('I',f),i)]=-1.
            elif L[f]>0:
                o=own[f]; tg=[q_[0] for q_ in o if q_[2]<0]
                if f in dl or tg[0] in E:
                    if (('F',f),0) not in ix2: flow(('F',f),[f],v,1.0)
                    for i in cs: e[i][(('F',f),i)]=1.
                else: oth_.setdefault(v,[]).append(f)
            else:
                src=[q_[0] for q_ in own[f] if q_[2]>0][0]
                if src in E:
                    if (('F',f),0) not in ix2: flow(('F',f),[f],v,1.0)
                    for i in cs: e[i][(('F',f),i)]=-1.
                else: rin.append(f)
        for v,fl in oth_.items():
            flow(('O',z),fl,v,2.0)
            for i in cs: e[i][(('O',z),i)]=1.
        if rin:
            flow(('R',z),rin,None,2.0)
            for i in cs: e[i][(('R',z),i)]=-1.
        for i in cs: rows.append((rhs[i],e[i],rhs[i]))
    for f in dl:
        if dl[f] in E and ub[ix[f]]>0:
            b_=SW[f]
            for z,kq,a,lo,hi in LIM[b_]:
                if z not in a_: continue
                It_=nd[z][3]
                for lim_,sg in ((hi,1.),(lo,-1.)):
                    if abs(lim_)<1e9:
                        w={i:sg*(a*q[i,kq]-lim_) for i in cs}; M_=max(w.values())
                        if M_>1e-12:
                            d={('p',z,i):w[i] for i in cs if w[i]}; d[b_]=M_; rows.append((-1e30,d,M_)); rows.append((-1e30,{(('F',f),i):w[i] for i in cs if w[i]},0.)); d={(('I',It_),i):w[i] for i in cs if w[i]}; d[b_]=2*M_; rows.append((-1e30,d,2*M_))
    k=len(nl); return rows,ix2,np.r_[lb,nl],np.r_[ub,nu],np.r_[cost,np.zeros(k)],np.r_[it,np.zeros(k,int)],info
if __name__=='__main__':
    E=set(map(int,sys.argv[4:])); R=comps(E,build(E,[])); print('columns',len(R[2]),'rows',len(R[0]),flush=True); tag='_'.join(map(str,sorted(E))); h=highs(*R[:6])
    for o,v in (('threads',int(sys.argv[3])),('time_limit',float(sys.argv[1])),('random_seed',int(sys.argv[2])),('mip_rel_gap',1e-5),('log_file','../gab/cm_%s.log'%tag),('log_to_console',False)): h.setOptionValue(o,v)
    h.run(); i=h.getInfo(); print('class',tag,h.modelStatusToString(h.getModelStatus()),i.objective_function_value,'bound',i.mip_dual_bound,'nodes',i.mip_node_count); xs=np.array(h.getSolution().col_value)[:len(ix)]; np.save('../gab/cm_%s.npy'%tag,xs)
    if len(xs): V={j:xs[ix[j]] for j in keep}; print('violated limits',[b for b in simulate(V)[1] if b[2]>1e-6])
