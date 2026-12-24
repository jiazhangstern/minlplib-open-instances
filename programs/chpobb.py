"""last stage for chp_shorttermplan2d: all on/off decisions fixed (chpfix.py), input ranges tightened by LPs under the cost limit, curves replaced by hulls on the smaller ranges, repeat. args: rounds procs target_factor(1-1e-4 or above 1 for the control)"""
import sys; A_=sys.argv[:]; sys.argv=['x','1','1','1','1']; from chp4b import *; import time,multiprocessing as mp
inf=highspy.kHighsInf; f=lambda v:max(min(v,inf),-inf); TG=UB*float(A_[3]); ONB=range(14,25); IS=set(I); H_=None
g=np.zeros(P.n); [g.__setitem__(j,c) for j,c in dict(P.g).items()]
def build(cuts,box6):
    lo=np.array([f(v) for v in P.lb]); up=np.array([f(v) for v in P.ub])
    for j in I:
        if j//T in ONB: lo[j]=up[j]=round(X[j])
    h=highspy.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',1); h.addVars(P.n,lo,up); h.changeColsCost(P.n,np.arange(P.n,dtype=np.int32),g); L=[]
    for k in range(P.m):
        l={j:c for j,c in J(k).items() if c}
        if k not in NL and l: L.append((f(P.cl[k]),f(P.cu[k]),l))
    for t,(a,b) in enumerate(box6): L+=[(-inf,0.,{6*T+t:1.,22*T+t:-b}),(0.,inf,{6*T+t:1.,22*T+t:-a})]
    L+=[(-inf,0.,c) for c in cuts]; st=[0];ix=[];va=[]
    for l,u,d_ in L: ix+=list(d_); va+=list(d_.values()); st.append(len(ix))
    h.addRows(len(L),np.array([r[0] for r in L],float),np.array([r[1] for r in L],float),len(ix),np.array(st[:-1],dtype=np.int32),np.array(ix,dtype=np.int32),np.array(va,float)); return h
def rng(j):
    h=H_; r=[]
    for sg in (1.,-1.):
        c=np.zeros(P.n); c[j]=sg; h.changeColsCost(P.n,np.arange(P.n,dtype=np.int32),c); h.run(); s=h.modelStatusToString(h.getModelStatus())
        if s!='Optimal': h.clearSolver(); h.run(); s=h.modelStatusToString(h.getModelStatus())
        r.append((s,h.getInfo().objective_function_value*sg if s=='Optimal' else None))
    return j,r
def mk(a): u,t,bx=a; chp2b.OV={(u[1],t):bx} if bx else {}; return Unit2(u,t)
if __name__=='__main__':
    t0=time.time(); cuts=pickle.load(open('runs/chp5_cuts.pkl','rb')); UN=[(u,t) for u in U for t in range(T) if round(X[u[1]*T+t])==1]; Q={(u[1],t):mk((u,t,None)) for u,t in UN}; bx={k:[tuple(map(float,b)) for b in q.box] for k,q in Q.items()}; b6=[bx.get((22,t),[(0.,1e3)])[0] for t in range(T)]; print('unit-hours on',len(UN),'target %.4f'%TG,'%.0fs'%(time.time()-t0),flush=True); done=False
    def lp(): 
        h=build(cuts,b6); h.run(); return h,h.modelStatusToString(h.getModelStatus())
    def separate():
        h,s=lp(); 
        for r in range(25):
            if s!='Optimal': return h,s,None
            x=np.array(h.getSolution().col_value); v=h.getInfo().objective_function_value; n=0
            for q in Q.values():
                c=q.sep(x)
                if c is None: continue
                c=c[1]
                if sum(a*x[j] for j,a in c.items())>1e-6: cuts.append(c); h.addRow(-inf,0.,len(c),np.array(list(c),dtype=np.int32),np.array(list(c.values()),float)); n+=1
            if not n: break
            h.run(); s=h.modelStatusToString(h.getModelStatus())
        return h,s,v
    for R_ in range(int(A_[1])):
        h,s,v=separate(); lst=max(sum(a*X[j] for j,a in c.items()) for c in cuts)
        print('round',R_,s,'bound %s'%(None if v is None else '%.4f'%v),'gap %.3e'%((UB-v)/UB if v else 0),'cuts',len(cuts),'listed point worst cut %.2e'%lst,'%.0fs'%(time.time()-t0),flush=True)
        if v is not None and v>=TG: print('PROVED: no solution with this schedule costs less than %.4f'%TG); done=True; break
        if s!='Optimal': print('LP status',s); break
        ix=np.nonzero(g)[0].astype(np.int32); h.addRow(-inf,TG,len(ix),ix,g[ix]); H_=h; js=[(b*T+t,(u[1],t),i) for u,t in UN for i,b in enumerate(u[0])]; w=0; ch=0
        with mp.get_context('fork').Pool(int(A_[2])) as po: rs=dict(po.imap_unordered(rng,[a[0] for a in js],chunksize=8))
        for j,k,i in js:
            (s1,a),(s2,b)=rs[j]
            if s1!='Optimal' or s2!='Optimal': 
                if 'nfeasible' in s1+s2: print('range LP infeasible',j,s1,s2)
                continue
            a,b=a-1e-6*(1+abs(a)),b+1e-6*(1+abs(b)); L,U_=bx[k][i]; a,b=max(a,L),min(b,U_)
            if b-a<.95*(U_-L): bx[k][i]=(a,b) if b>a+1e-6 else ((a+b)/2-1e-6,(a+b)/2+1e-6); ch+=1
            w+=(b-a)/max(U_-L,1e-12)
        b6=[bx.get((22,t),[(0.,1e3)])[0] for t in range(T)]; out=max(max(bx[k][i][0]-X[j],X[j]-bx[k][i][1]) for j,k,i in js)
        for u,t in UN: Q[u[1],t]=mk((u,t,bx[u[1],t]))
        print('   ranges shrunk',ch,'of',len(js),'mean factor %.3f'%(w/len(js)),'listed point outside by %.2e'%max(out,0),'%.0fs'%(time.time()-t0),flush=True); pickle.dump((bx,cuts),open('runs/chpobb_%s.pkl'%A_[3],'wb'))
        if not ch: print('no more shrinking'); break
    print('END',done)
