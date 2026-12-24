"""waterful2 on one range of s1: relaxation MIP under the cost limit, flow pieces added where the relaxed solution underestimates; infeasible = no solution under the limit in this range. python wfad.py s1lo s1hi seconds [fac]"""
from wful import *; import wful
UBEST=min(objective(P,np.array(solx(P,d),float)) for d in readsol('waterful2').values()); 
def arcs(M,x):
    idx=M[0]; out=[]
    for a in range(56):
        if x[idx['z',a]]<.5: continue
        ps=sorted({k[2] for k in M[8][a]}); xs=np.array([sum(x[idx['x',a,p,e]] for p in ps) for e in range(7)]); vs=np.array([sum(x[idx['v',a,p,e]] for p in ps) for e in range(7)]); q=vs.sum(); h=x[idx['h',a]]
        # true cheapest pipe for this flow and head loss
        need=q*q*(r[a]@xs); out.append((max(0.,need-h),a,q,h,xs))
    return out
def true_cost(a,q,h):
    """cheapest mix of two diameters with loss <=h and enough capacity"""
    best=1e9; k=r[a]*q*q
    for e in range(7):
        if k[e]<=h+1e-12 and qm[a,e]>=q-1e-12: best=min(best,c[a,e])
        for f in range(e+1,7):
            lo,hi=0.,1.                                              # share of the larger one, f
            if k[e]>h: lo=max(lo,(k[e]-h)/(k[e]-k[f]) if k[e]>k[f] else 2.)
            if qm[a,e]<q: lo=max(lo,(q-qm[a,e])/(qm[a,f]-qm[a,e]) if qm[a,f]>qm[a,e] else 2.)
            if lo<=1: best=min(best,c[a,e]+lo*(c[a,f]-c[a,e]))
    return best
HP=10.2*TD                                                               # price of one metre of head at both sources
def repair(a,q,h):
    """cheapest way to really carry flow q: a mix of two diameters that is fast enough, plus missing head bought at the pumps"""
    best=1e9; k=r[a]*q*q
    for e in range(7):
        for f in range(e,7):
            P_=[0.,1.] if f>e else [0.]
            if f>e and k[e]>k[f] and k[f]<h<k[e]: P_.append((k[e]-h)/(k[e]-k[f]))
            if f>e and qm[a,e]<q<qm[a,f]: P_.append((q-qm[a,e])/(qm[a,f]-qm[a,e]))
            for l in P_:
                if (1-l)*qm[a,e]+l*qm[a,f]>=q-1e-9: best=min(best,(1-l)*c[a,e]+l*c[a,f]+HP*max(0.,(1-l)*k[e]+l*k[f]-h))
    return best
def solve(s1,TL,fac=-9e-5,log=True,qr=None,t0=None,tx=None,info=None):
    t0=t0 or time.time(); lim=UBEST*(1+fac); qr={} if qr is None else qr; rnd=0; bd=0.; tx={} if tx is None else tx; info={} if info is None else info; HCP=[15.25+UBEST/10.2/TD+.1]*8; NSP=int(os.environ.get('NSP','8'))
    while time.time()-t0<TL:
        M=model(s1,qr,.01*1.5**np.arange(14),HCP,tx=tx); idx=M[0]; by=collections.defaultdict(list); [by[k[1]].append(k) for k in idx if isinstance(k,tuple) and k[0]=='x']; by={a:[(0,0,p) for p in sorted({k[2] for k in v})] for a,v in by.items()}; M=(*M,by); h=highs(M[:8],True,max(1.,TL-(time.time()-t0)),gap=float(os.environ.get('GAP','0')) or max(.01,min(.08,.5*(1-bd/lim)))); nz=np.nonzero(M[3])[0]; h.addRow(-INF,lim,len(nz),nz.astype(np.int32),M[3][nz]); t=time.time(); h.run(); st=h.modelStatusToString(h.getModelStatus()); i=h.getInfo(); rnd+=1
        if st=='Infeasible': print('RANGE',s1,'CLOSED rounds',rnd,'pieces',sum(len(v)-1 for v in qr.values()),'%.0fs'%(time.time()-t0),flush=True); return True,qr
        if i.primal_solution_status!=2: print('RANGE',s1,'stopped',st,'bound %.3f'%i.mip_dual_bound,'pieces',sum(len(v)-1 for v in qr.values()),'%.0fs'%(time.time()-t0),flush=True); return False,qr
        bd=max(bd,i.mip_dual_bound); x=np.array(h.getSolution().col_value); A=arcs(M,x); E=[]
        for d,a,q,hh,xs in A: E.append((repair(a,q,hh)-float(c[a]@xs),a,q,hh))                 # a larger pipe, or the missing head bought at the pumps, whichever is cheaper
        E.sort(reverse=True); sp_=0
        for g,a,q,hh in E: tx.setdefault(a,[]).append(float(q))                          # exact tangent at the flows of this solution
        for g,a,q,hh in E[:NSP]:
            if g<float(os.environ.get('REL','.05'))*max(1e-9,E[0][0]) or g<1e-6: continue
            br=qr.setdefault(a,[0.,float(qm[a].max())]); k=int(np.searchsorted(br,q)); lo,hi=br[max(0,k-1)],br[min(k,len(br)-1)]; w=hi-lo
            if w<1e-7: continue
            m=min(max(q,lo+.1*w),hi-.1*w); br.append(float(m)); br.sort(); sp_+=1
        s_=x[idx['s1']]; H1,H2=x[idx['H',0]],x[idx['H',1]]; pt=10.2*(s_*(H1-6.5)+(TD-s_)*(H2-3.25)); pe=10.2*(x[idx['p',0]]+x[idx['p',1]])
        if log and (rnd%log==0 if isinstance(log,int) and log>1 else True): print('  ',rnd,'value %.2f bound %.2f'%(i.objective_function_value,i.mip_dual_bound),'pipe error %.2f'%sum(max(0,e[0]) for e in E),'pump error %.2f'%(pt-pe),'split',[(ARC[a],round(q,3),round(g,2)) for g,a,q,hh in E[:3]],'nodes',i.mip_node_count,'%.1fs total %.0fs'%(time.time()-t,time.time()-t0),flush=True)
        pie=sum(max(0,e[0]) for e in E); info.update(bound=bd,value=i.objective_function_value,pipe=pie,pump=pt-pe,rounds=rnd,true=min(info.get('true',1e9),i.objective_function_value+pie+pt-pe))
        if info.get('split') and pt-pe>max(.35*(lim-i.objective_function_value),.5*pie,1e-3): return False,qr                         # the width of the source range is what is left: split it
        if sp_==0: print('RANGE',s1,'nothing to split; value %.4f'%i.objective_function_value,'pump error %.3f'%(pt-pe)); return False,qr
    print('RANGE',s1,'time'); return False,qr
if __name__=='__main__': print('best',UBEST); solve((float(sys.argv[1]),float(sys.argv[2])),float(sys.argv[3]),float(sys.argv[4]) if len(sys.argv)>4 else -9e-5)
