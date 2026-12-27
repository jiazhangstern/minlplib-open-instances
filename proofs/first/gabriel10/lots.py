"""lots.py SECONDS SEED THREADS [allowed tanks | all]: flow model + integer lot counters (sums of switches): per source, demand, tank and prefix of periods"""
from sim import *; import math
_,_,_,ROWS,LB,UB,COST,IT=M
def build(allowed,ben=[],prefix=True):
    rows=list(ROWS); lb=LB.copy(); ub=UB.copy(); cost=COST.copy(); it=IT.copy(); ix2=dict(ix); new=[]
    if allowed is not None:
        for f,z in dl.items():
            if z not in allowed: ub[ix[f]]=0.; ub[ix[SW[f]]]=0.
    # terminals: rows of the balance  +I_t - I_{t-1} + out = arr   (sources)   / +I_t - I_{t-1} - in = -dem
    Tm={}; inv=set()
    seq=[(i,r,c0) for i,(k,r,c0) in enumerate(g.lin)]; chains=[]
    I_={j for _,r,_ in seq for j in r if j not in SW}      # inventories have no switch
    first=[(r,c0) for _,r,c0 in seq if sum(j in I_ for j in r)==1]; first=[x_ for x_ in first if all(True for _ in x_)]
    nxt={}
    for _,r,c0 in seq:
        p_=[j for j in r if j in I_ and r[j]<0]; n_=[j for j in r if j in I_ and r[j]>0]
        if p_ and n_: nxt[p_[0]]=(n_[0],r,c0)
    starts=[(r,c0) for _,r,c0 in seq if not any(j in I_ and r[j]<0 for j in r)]
    for r,c0 in starts:
        I=[j for j in r if j in I_][0]; ch=[(I,r,c0)]
        while ch[-1][0] in nxt: ch.append(nxt[ch[-1][0]])
        chains.append(ch)
    def counter(name,bs,lo=0):
        ix2[name]=len(ub)+len(new); new.append((lo,len(bs))); d={b:-1. for b in bs}; d[name]=1.; rows.append((0.,d,0.))
    info=[]
    for ci_,ch in enumerate(chains):
        src=sum(v>0 for _,r,_ in ch for j,v in r.items() if j not in I_)>0 ; acc=[]; tot=0.; dest={}
        for t,(I,r,c0) in enumerate(ch):
            fl=[j for j in r if j not in I_ and ub[ix[j]]>0]; tot+=c0; acc+=[SW[f] for f in fl]; need=(tot-2.0) if src else -tot
            for f in fl: dest.setdefault(Nm[f][0] if f in Nm else 'direct%.1f'%P.g[f],[]).append(SW[f])
            lo=max(0,math.ceil(need-1e-6))
            if prefix or t==len(ch)-1: counter(('pre',ci_,t),list(acc),lo)
        info.append((ci_,'source' if src else 'demand',len(ch),round(tot,3),lo)); 
        for n,bs in dest.items(): counter(('dst',ci_,n),bs)
        byt={}
    into={}
    for z in range(16):
        bs=[SW[f] for f,o in own.items() if ub[ix[f]]>0 and any(q_[0]==z and q_[2]<0 for q_ in o) and any(q_[2]>0 for q_ in o)]; counter(('tin',z),bs)
    n=len(ub)+len(new); lb=np.r_[lb,[a for a,_ in new]]; ub=np.r_[ub,[b for _,b in new]]; cost=np.r_[cost,np.zeros(len(new))]; it=np.r_[it,np.ones(len(new),int)]
    return rows+ben,ix2,lb,ub,cost,it,info
if __name__=='__main__':
    al=None if sys.argv[4:]==['all'] else set(map(int,sys.argv[4:])); ben=pickle.load(open('../gab/state0.pkl','rb'))[0] if al is None or al else []; R=build(al,ben); print('chains',R[6]); tag='all' if al is None else '_'.join(map(str,sorted(al)))
    h=highs(*R[:6]); 
    for o,v in (('threads',int(sys.argv[3])),('time_limit',float(sys.argv[1])),('random_seed',int(sys.argv[2])),('mip_rel_gap',1e-5),('log_file','../gab/lots_%s.log'%tag),('log_to_console',False)): h.setOptionValue(o,v)
    h.run(); i=h.getInfo(); print('allowed',tag,h.modelStatusToString(h.getModelStatus()),i.objective_function_value,'bound',i.mip_dual_bound,'nodes',i.mip_node_count); np.save('../gab/lots_%s.npy'%tag,np.array(h.getSolution().col_value)[:len(ix)])
