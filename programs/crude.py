"""crude.py name mode seconds [threads]: MILP relaxations of the crude oil scheduling models. mode: drop | mc (McCormick) | pwK (volume or fraction split into K pieces)"""
import sys,time,math; from show import *; import highspy, collections
nm,mode,TL=sys.argv[1],sys.argv[2],float(sys.argv[3]); th=int(sys.argv[4]) if len(sys.argv)>4 else 1
P=read(nm); J=lambda k:(P.J[k] if isinstance(P.J[k],dict) else dict(P.J[k])); lb=np.array(P.lb,float); ub=np.array(P.ub,float); BL=[]; LR=[]
for k in range(P.m):
    if P.con[k] and P.con[k][0]!='n':
        p=full_poly(P,k); q=[(t,c) for t,c in p.items() if len(t)==2]; l=[(t,c) for t,c in p.items() if len(t)==1 and c]; assert len(q)==1 and len(l)==1 and P.cl[k]==P.cu[k]==0,(k,p); (a,b),c=q[0]; BL.append((l[0][0][0],a,b,-c/l[0][1]))
    else: LR.append((J(k),P.cl[k],P.cu[k]))
fr=collections.Counter(a for w,a,b,c in BL for a in (a,)); fb=collections.Counter(b for w,a,b,c in BL); print(nm,'bilinear',len(BL),'factor bounds',collections.Counter((lb[a],ub[a]) for w,a,b,c in BL).most_common(4),collections.Counter((lb[b],ub[b]) for w,a,b,c in BL).most_common(6),'coef',set(c for *_,c in BL))
X=max([np.array(solx(P,d),float) for d in readsol(nm).values()],key=lambda x:objective(P,x)); print('listed',objective(P,X),'sense',P.sense)
if __name__=='__main__':
    h=highspy.Highs(); h.setOptionValue('threads',th); h.setOptionValue('time_limit',TL); h.setOptionValue('mip_rel_gap',1e-6); h.setOptionValue('output_flag',True); h.setOptionValue('mip_min_logging_interval',60.); inf=highspy.kHighsInf; n=P.n; f=lambda v:max(min(v,inf),-inf)
    h.addVars(n,np.array([f(v) for v in lb]),np.array([f(v) for v in ub])); g=np.zeros(n)
    for j,c in dict(P.g).items(): g[j]=c
    h.changeColsCost(n,np.arange(n,dtype=np.int32),g); h.changeObjectiveSense(highspy.ObjSense.kMaximize); I=np.array(sorted(P.int),dtype=np.int32); h.changeColsIntegrality(len(I),I,np.array([highspy.HighsVarType.kInteger]*len(I)))
    add=lambda d,a,b:h.addRow(f(a),f(b),len(d),np.array(list(d),dtype=np.int32),np.array(list(d.values()),float))
    for l,a,b in LR:
        if l: add(l,a,b)
    if mode!='drop':
        for w,a,b,c in BL:           # w=c*a*b
            la,ua,l_,u_=lb[a],ub[a],lb[b],ub[b]
            for (x,y,s) in ((la,l_,1),(ua,u_,1),(ua,l_,-1),(la,u_,-1)):
                if math.isfinite(x) and math.isfinite(y): d={w:1.,a:-c*y,b:-c*x}; add(d,-c*x*y if s>0 else -inf, inf if s>0 else -c*x*y)
    t=time.time(); h.run(); i=h.getInfo(); print('RESULT',nm,mode,h.modelStatusToString(h.getModelStatus()),'bound %.4f best %.4f nodes %d %.0fs'%(i.mip_dual_bound,i.objective_function_value,i.mip_node_count,time.time()-t),flush=True)
