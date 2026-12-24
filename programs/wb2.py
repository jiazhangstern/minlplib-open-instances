"""waternd_blacksburg, smaller model: net flow range per pipe first, directions fixed where possible, then the convex model of wb.py is rebuilt on those ranges.
 usage: wb2.py tighten_seconds mip_seconds threads"""
import sys,time,pickle; from wb import *
H=highspy; INF=H.kHighsInf; U=118250.9; b1=1+1/a; TD=sum(dem.values())
class Mod:
    def __init__(s,rg,live,th=1):
        h=s.h=H.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',th); s.n=0; s.c=[]; s.nc=0; s.rg=rg; s.live=live; s.p={v:s.var(H0-B[v]['up'],H0-B[v]['lo']) for v in dem}; s.p[src]=s.var(0,0); s.Y={}
        for q in PQ:
            C,A,i,j=pipe[q]; su={}; L,V=rg[q]; hd={s.p[j]:1.,s.p[i]:-1.}
            for sg in (1,-1):
                lo,hi=(max(L,0.),V) if sg==1 else (max(-V,0.),-L)
                if hi<=1e-9: continue
                for d in area[A]:
                    if (q,sg,d) not in live: continue
                    k=K(q,d); Qm=2000*area[A][d]; dn=j if sg==1 else i; up=i if sg==1 else j
                    if dn==src: continue
                    cap=H0-B[dn]['lo']+1e-6; h1=min(hi,Qm,(cap/k)**(1/a)*(1+1e-9))
                    if h1<lo-1e-9: continue
                    y=s.var(0,1,cost[d]); x=s.var(0,h1); D=s.var(0,cap); e=s.var(0,INF); f=s.var(0,INF); s.Y[q,sg,d]=(y,x,D,e,f,k,lo,h1); su[y]=1.; hd[D]=-float(sg)
                    s.row(-INF,0,{x:1.,y:-h1}); s.row(0,INF,{x:1.,y:-lo}); dl,dh=k*lo**a,k*h1**a; m=(dh-dl)/(h1-lo) if h1>lo+1e-9 else 0.; s.row(-INF,0,{D:1.,x:-m,y:-(max(dl-m*lo,dh-m*h1)+1e-9)})
            s.row(1,1,su); s.row(0,0,hd)
        for v in dem:
            r={}
            for q,c in inc[v].items():
                for (q2,sg,d),z in s.Y.items():
                    if q2==q: r[z[1]]=-c*sg
            s.row(dem[v],dem[v],r)
        r={s.p[v]:-dem[v] for v in dem}
        for z in s.Y.values(): r[z[3]]=1.; r[z[4]]=1.
        s.row(-INF,0,r); s.row(-INF,U,{z[0]:cost[k[2]] for k,z in s.Y.items()}); s.all=np.arange(s.n,dtype=np.int32); s.CO=np.array(s.c)
        for k,z in s.Y.items():
            for g in ((0.,.33,.67,1.) if z[7]>z[6]+1e-9 else (1.,)): Q0=z[6]+g*(z[7]-z[6]); s.tan(k,Q0,z[5]*Q0**a)
        s.log=''
    def var(s,l,u,c=0.): s.h.addCol(c,l,u,0,[],[]); s.n+=1; s.c.append(c); return s.n-1
    def row(s,l,u,d): s.h.addRow(l,u,len(d),np.array(list(d),dtype=np.int32),np.array(list(d.values()),dtype=float))
    def tan(s,key,Q0,D0,w='pef'):
        y,x,D,e,f,k,lo,hi=s.Y[key]
        if Q0>1e-9 and 'p' in w: s.row(-INF,0,{x:k*a*Q0**(a-1),y:-k*(a-1)*Q0**a,D:-1.}); s.nc+=1
        if Q0>1e-9 and 'e' in w: s.row(-INF,0,{x:k*Q0**a,y:-k*Q0**(a+1)*(1-1/(a+1)),e:-1.}); s.nc+=1
        if D0>1e-9 and 'f' in w: c=a/(a+1)*k**(-1/a); s.row(-INF,0,{D:c*b1*D0**(b1-1),y:-c*(b1-1)*D0**b1,f:-1.}); s.nc+=1
    def sep(s,x,tol):
        m=0
        for key,(y,X,D,e,f,k,lo,hi) in s.Y.items():
            yy=x[y]
            if yy<1e-6: continue
            Q0,D0=max(x[X],0)/yy,max(x[D],0)/yy
            if yy*k*Q0**a-x[D]>tol: s.tan(key,Q0,0,'p'); m+=1
            if yy*k*Q0**(a+1)/(a+1)-x[e]>tol: s.tan(key,Q0,0,'e'); m+=1
            if yy*a/(a+1)*k**(-1/a)*D0**b1-x[f]>tol: s.tan(key,0,D0,'f'); m+=1
        return m
    def solve(s,c=None):
        s.h.changeColsCost(s.n,s.all,s.CO if c is None else c); s.h.run(); st=s.h.getModelStatus()
        return np.inf if st==H.HighsModelStatus.kInfeasible else s.h.getInfo().objective_function_value if st==H.HighsModelStatus.kOptimal else None
    def root(s,mx=40):
        for it in range(mx):
            o=s.solve()
            if o is None or o==np.inf or s.sep(np.array(s.h.getSolution().col_value),1e-5)==0: break
        return o
    def net(s,q): 
        c=np.zeros(s.n)
        for (q2,sg,d),z in s.Y.items():
            if q2==q: c[z[1]]=sg
        return c
def flow0(th=1):      # potential flow from one source has no cycles, so |q| <= total demand; plus flow balance and the velocity limit
    h=H.Highs(); h.setOptionValue('output_flag',False); h.setOptionValue('threads',th); ix={}
    for q in PQ: w=min(TD,2000*max(area[pipe[q][1]].values())); ix[q]=len(ix); h.addCol(0,-w,w,0,[],[])
    for v in dem: h.addRow(dem[v],dem[v],len(inc[v]),np.array([ix[q] for q in inc[v]],dtype=np.int32),np.array([-c for c in inc[v].values()]))
    r={}
    for q in PQ:
        o=[]
        for sg in (1,-1): h.changeColCost(ix[q],float(sg)); h.run(); o.append(sg*h.getInfo().objective_function_value)
        h.changeColCost(ix[q],0.); r[q]=(o[0]-1e-7,o[1]+1e-7)
    return r
if __name__=='__main__':
    TT,TM_,th=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); t0=time.time(); rg=flow0(); live={(q,sg,d) for q in PQ for sg in (1,-1) for d in area[pipe[q][1]]}
    print('pipes with fixed flow',sum(v-l<1e-5 for l,v in rg.values()),'fixed direction',sum(l>0 or v<0 for l,v in rg.values()),'total demand',round(TD,3),flush=True)
    rd=0
    while time.time()-t0<TT:
        M_=Mod(rg,live); o=M_.root(); w0=sum(v-l for l,v in rg.values()); n0=len(M_.Y); live&=set(M_.Y); red=M_.h.getSolution().col_dual
        for q in PQ:
            l,v=rg[q]
            if v-l<1e-5 or time.time()-t0>TT: continue
            c=M_.net(q); A1=M_.solve(c); A2=M_.solve(-c)
            if A1 is not None and np.isfinite(A1): l=max(l,A1-1e-6*(1+abs(A1)))
            if A2 is not None and np.isfinite(A2): v=min(v,-A2+1e-6*(1+abs(A2)))
            rg[q]=(l,v)
        for key in list(M_.Y):
            if time.time()-t0>TT: break
            y=M_.Y[key][0]; M_.h.changeColBounds(y,1.,1.); z=M_.solve()
            if z is not None and z>U+1e-3: live.discard(key); M_.h.changeColBounds(y,0.,0.)
            else: M_.h.changeColBounds(y,0.,1.)
        w1=sum(v-l for l,v in rg.values()); rd+=1; print('round',rd,'choices',n0,'->',len(live),'flow width %.3f -> %.3f'%(w0,w1),'bound %.2f'%o,'cuts',M_.nc,'%.0fs'%(time.time()-t0),flush=True); pickle.dump((rg,live),open('runs/wb.pkl','wb'))
        if w1>.98*w0 and len(live)>.98*n0: break
    M_=Mod(rg,live,th); print('final root %.2f'%M_.root(),'choices',len(M_.Y),'most per pipe',max(sum(1 for k in M_.Y if k[0]==q) for q in PQ),'pipes with both directions',sum(1 for q in PQ if len({k[1] for k in M_.Y if k[0]==q})==2),flush=True)
    h=M_.h; h.changeColsCost(M_.n,M_.all,M_.CO)
    for z in M_.Y.values(): h.changeColIntegrality(z[0],H.HighsVarType.kInteger)
    h.setOptionValue('mip_rel_gap',2e-5); h.setOptionValue('mip_feasibility_tolerance',1e-7); r=0; t1=time.time()
    while time.time()-t1<TM_:
        h.setOptionValue('time_limit',h.getRunTime()+max(30.,min(TM_-(time.time()-t1),max(120.,TM_/3)))); h.run(); I=h.getInfo(); st=h.getModelStatus(); ok=I.primal_solution_status==2; m=M_.sep(np.array(h.getSolution().col_value),1e-6) if ok else 0
        print('MIP round',r,str(st)[18:],'bound %.4f'%I.mip_dual_bound,'value %.4f'%I.objective_function_value,'nodes',I.mip_node_count,'new cuts',m,'gap to listed %.2e'%((U-I.mip_dual_bound)/U),'%.0fs'%(time.time()-t0),flush=True); r+=1
        if st==H.HighsModelStatus.kInfeasible or (st==H.HighsModelStatus.kOptimal and m==0): print('FINISHED',flush=True); break
