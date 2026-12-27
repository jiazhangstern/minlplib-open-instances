"""flow.py NAME SECONDS SEED: relaxation without qualities: all linear rows without quality variables; the pairs b_in + b_out <= 1 of a tank and period through one mode binary y (b_in <= y, b_out <= 1-y)."""
import sys; sys.path[:0]=['work','.']; from gabm import *; import highspy
def model(nm,cuts=None):
    g=G(nm); P=g.P; Cs=set(g.cloc); keep=[j for j in range(P.n) if j not in Cs]; ix={j:i for i,j in enumerate(keep)}; sw={}; pack=set(); rows=[]
    for k in g.rest:
        r={j:v for j,v in P.J[k].items() if v}; assert not Cs&set(r)
        if len(r)==2 and P.cu[k]==1 and all(j in g.B and v==1 for j,v in r.items()): pack.add(tuple(sorted(r))); continue
        b=[j for j in r if j in g.B]; f=[j for j in r if j not in g.B]
        if len(b)==1 and len(f)==1 and P.cu[k]==0 and r[f[0]]>0: sw.setdefault(f[0],[]).append(b[0])
        rows.append((P.cl[k],r,P.cu[k]))
    for k,r,c in g.linall: rows.append((c,{j:v for j,v in r.items() if v},c))
    Iv={r[3] for r in g.nodes}; ny=0; cov=set()
    for z,L,c0,It,up,init,C in g.nodes:
        i_=[b for f in L if L[f]<0 and f not in Iv for b in sw[f]]; o_=[b for f in L if L[f]>0 and f!=It for b in sw[f]]; pr={tuple(sorted((a,b))) for a in i_ for b in o_}; assert pr<=pack; cov|=pr; y=len(keep)+ny; ny+=1; ix['y',z]=y
        for b in i_: rows.append((-1e30,{b:1.,('y',z):-1.},0.))
        for b in o_: rows.append((-1e30,{b:1.,('y',z):1.},1.))
    rest=pack-cov; print(nm,'columns',len(keep)+ny,'pairs',len(pack),'covered by modes',len(cov),'left',len(rest),flush=True)
    for a,b in rest: rows.append((-1e30,{a:1.,b:1.},1.))
    n=len(keep)+ny; lb=np.r_[np.array(P.lb)[keep],np.zeros(ny)]; ub=np.r_[np.array(P.ub)[keep],np.ones(ny)]; c=np.zeros(n); it=np.zeros(n,int); it[len(keep):]=1
    for j,v in P.g.items():
        if v: c[ix[j]]=v
    for j in g.B: it[ix[j]]=1
    return g,keep,ix,rows,lb,ub,c,it
def highs(rows,ix,lb,ub,c,it,maxim=True):
    h=highspy.Highs(); lp=highspy.HighsLp(); lp.num_col_=len(c); lp.num_row_=len(rows); lp.col_cost_=c; lp.col_lower_=lb; lp.col_upper_=np.minimum(ub,1e30); lp.sense_=highspy.ObjSense.kMaximize if maxim else highspy.ObjSense.kMinimize
    lp.row_lower_=np.array([max(a,-1e30) for a,_,_ in rows]); lp.row_upper_=np.array([min(b,1e30) for _,_,b in rows]); st=[0]; ii=[]; vv=[]
    for _,r,_ in rows:
        for j,v in r.items(): ii.append(ix[j]); vv.append(v)
        st.append(len(ii))
    lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=np.array(st); lp.a_matrix_.index_=np.array(ii); lp.a_matrix_.value_=np.array(vv,float); lp.integrality_=[highspy.HighsVarType.kInteger if i else highspy.HighsVarType.kContinuous for i in it]; h.passModel(lp); return h
if __name__=='__main__':
    nm,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); g,keep,ix,rows,lb,ub,c,it=model(nm); h=highs(rows,ix,lb,ub,c,it,g.P.sense=='max'); h.setOptionValue('threads',1); h.setOptionValue('random_seed',seed); h.setOptionValue('time_limit',tl); h.setOptionValue('mip_rel_gap',1e-6); h.run(); i=h.getInfo(); print('RESULT',nm,h.modelStatusToString(h.getModelStatus()),'primal',i.objective_function_value,'bound',i.mip_dual_bound)
    np.savez_compressed('../gab/flow_%s_%d.npz'%(nm,seed),x=np.array(h.getSolution().col_value),keep=keep)
