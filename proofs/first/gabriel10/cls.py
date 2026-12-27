"""classes by the set of tanks that deliver: cls.py SECONDS [allowed tank numbers]   deliveries of all other tanks are fixed to zero (flow model + component cuts)"""
from joint import *
M=model('gabriel10'); g,keep,ix,rows,lb,ub,c,it=M; P=g.P; Iv={r[3]:r[0] for r in g.nodes}; nd={r[0]:r for r in g.nodes}; prev={}
for r in g.nodes: f=[f for f in r[1] if f in Iv and f!=r[3]]; prev[r[0]]=Iv[f[0]] if f else None
def root(z):
    k=0
    while prev[z] is not None: z=prev[z]; k+=1
    return z,k
Z=sorted({root(z)[0] for z in nd}); ti={z:i for i,z in enumerate(Z)}; own={}
for r in g.nodes:
    z,t=root(r[0])
    for f in r[1]:
        if f!=r[3] and f not in Iv: own.setdefault(f,[]).append((ti[z],t,r[1][f]))
dl={f:o[0][0] for f,o in own.items() if len(o)==1 and o[0][2]>0}      # deliveries: leave a tank, enter no tank
if __name__=='__main__':
    ok=set(map(int,sys.argv[2:])); 
    for f,z in dl.items():
        if z not in ok: ub[ix[f]]=0.
    ben=pickle.load(open('../gab/state.pkl','rb'))[0] if ok else []; h=highs(rows+ben,ix,lb,ub,c,it); h.setOptionValue('threads',1); h.setOptionValue('time_limit',float(sys.argv[1])); h.setOptionValue('mip_rel_gap',1e-5); h.setOptionValue('log_file','../gab/cls_%s.log'%'_'.join(map(str,sorted(ok)))); h.setOptionValue('log_to_console',False); h.run(); i=h.getInfo(); print('deliveries',len(dl),'allowed tanks',sorted(ok),h.modelStatusToString(h.getModelStatus()),i.objective_function_value,'bound',i.mip_dual_bound); np.save('../gab/cls_%s.npy'%'_'.join(map(str,sorted(ok))),np.array(h.getSolution().col_value))
