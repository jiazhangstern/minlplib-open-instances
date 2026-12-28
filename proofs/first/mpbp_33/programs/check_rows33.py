"""mpbp_33 (34): true plans of many kinds against every row family of the published proof model (lean.py with mc, thresholds of both sets, rows for T and S, patterns of tank 4 and of a second tank, escape term).
two tests per plan and model: (1) all columns are computed from the true plan (y, content, credit, loss of a delivery, on/off of the thresholds, end stage) and every row and every bound is evaluated; (2) transfers and flows fixed, the integer model must be feasible with at least the true value.
python work/check_rows33.py NN SECONDS SEED"""
import sys,os,time; sys.path[:0]=['work','.']
import rowfam; rowfam.on()
from divplans import *
from check_relax import shift
import lean, pgrid, escape
def truth(cm,m,V,f,z):
    """all columns of the lean model from the true plan"""
    d=lean.data(cm); Ts,lim,L=d['Ts'],d['lim'],d['L']; x_,A,_=cm.recover(f,z); x=np.zeros(len(m.c)); K=1-L; cr=lambda b,t:(L*A[b,t].sum()-A[b,t][0]) if t>=0 else 0.
    for i in m.z: x[m.z[i]]=z[i]; x[m.f[i]]=f[i] if z[i] else 0.
    for (b,t),j in m.y.items(): x[j]=any(z[i] and a[2]==b and a[3]==t for i,a in enumerate(cm.arcs)); x[m.inv[b,t]]=A[b,t].sum(); x[m.cr[b,t]]=cr(b,t)
    for b in {k[0] for k in m.y}:
        for v in V:
            w=None; L_=[]
            for t in range(Ts+1):
                am=A[b,t].sum(); q=A[b,t][0]/am if am>1e-6 else None; L_.append(None if q is None else float(q>=v))
                if q is None and t and not x[m.y[b,t]]: L_[-1]=L_[-2]
            for t in range(Ts+1):          # empty so far: any side; take the next known one while no filling lies between
                if L_[t] is None: L_[t]=next((L_[s] for s in range(t+1,Ts+1) if L_[s] is not None and not any(x[m.y[b,r]] for r in range(t+1,s+1))),L_[t-1] if t and not x[m.y[b,t]] else 0.)
                x[m.w[b,t,v]]=L_[t]
    for i,j in m.g.items():
        a=cm.arcs[i]; am=A[a[1],a[3]-1].sum() if a[3] else 0.; x[j]=(L-(A[a[1],a[3]-1][0]/am if am>1e-9 else 0.))*f[i] if z[i] else 0.
    for (b,d_),j in m.F.items():
        x[j]=sum(f[i] for i,a in enumerate(cm.arcs) if z[i] and a[1]==b and a[2]==d_ and a[3]>Ts); x[j+1]=float(x[j]>0)          # j+1: the on/off variable k made right after F
    one=[j for j in range(len(m.c)) if m.l[j]==m.u[j]==1]; x[one[0]]=1.; return x,A
if __name__=='__main__':
    n,tl,seed=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); cm=CM('mpbp_'+n); rng=np.random.default_rng(seed+1); D=lean.data(cm); Ts,L=D['Ts'],D['L']; S=rowfam.Stat(); sets=[[.42,.459],[.42,.45,.456,.4595]] if n=='33' else [[L-.02,L-.001]]; k=nm=bad=badb=bad2=pre=0; vs=[]; kinds={}; TT=[]; dif=[]; pats=set(); vm=0.
    for f,z,v0,kind in plans(cm,n,tl,seed):
        f2,z2=shift(cm,f,z); x2,_,_=cm.recover(f2,z2); vi=violation(cm.P,x2); v2=float(objective(cm.P,x2))
        if vi>1e-6: print('shifted plan has violation',vi,v0); continue
        vm=max(vm,vi); k+=1; vs.append(v2); kinds[kind]=kinds.get(kind,0)+1; T=sum(z2[i] for i,a in enumerate(cm.arcs) if a[3]<=Ts); s=sum(z2[i] for i,a in enumerate(cm.arcs) if a[3]<=Ts and a[1] in cm.S); TT.append((T,s))
        for V in sets:
            wide=rng.random()<.3; m=lean.build(cm,V,True,extra=['T:%d:%d'%((0,T+int(rng.integers(3))) if wide else (T,T)),'S:%d:%d'%((max(0,s-int(rng.integers(3))),999) if wide else (s,s))])
            out=[i for i in range(len(z2)) if z2[i] and cm.arcs[i][3]<=Ts and i not in m.z]
            if out: bad+=1; print('NOT CONTAINED: transfers not in the model',[cm.arcs[i][1:4] for i in out],v0,flush=True); continue
            P=[]
            for b in [4]+([int(rng.choice([3,7,2,5,6]))] if rng.random()<.5 else []):
                Z=pgrid.deliv(cm,m,b); per=sorted(Z); bits=''.join('1' if any(z2[i] for i,a in enumerate(cm.arcs) if a[1]==b and a[3]==t) else '0' for t in per); P.append((b,bits))
            pgrid.fix(cm,m,P,False); pats.add(P[0][1]); nr=len(m.rl); x,A=truth(cm,m,V,f2,z2); cut=float(rng.choice([7995.45,v2-1,v2+100])); e,x0,_=escape.escape(m,cut); xe=np.append(x,0.); nm+=1
            w=S.add(m,xe,'%.3f'%v2); b_=max(float(np.max(np.array(m.l)-xe)),float(np.max(xe-np.array(m.u)))); we=rowfam.Stat().add(m,x0)          # x0: the empty plan with e=1
            if w>1.1e-6: bad+=1; print('ROW VIOLATED %.2e'%w,v2,kind,[t for t,q in S.D.items() if q[3]>1.1e-6],flush=True)
            if b_>1.1e-6: badb+=1; j=int(np.argmax(np.maximum(np.array(m.l)-xe,xe-np.array(m.u)))); print('BOUND VIOLATED %.2e'%b_,v2,kind,'column',j,m.nm[j],m.l[j],m.u[j],xe[j],flush=True)
            if we>1e-7: bad+=1; print('empty plan violates a row',we,flush=True)
            val=float(np.dot(m.c,xe)); 
            for i in m.z: m.l[m.z[i]]=m.u[m.z[i]]=float(z2[i]); m.l[m.f[i]]=max(0.,f2[i]-1e-5) if z2[i] else 0.; m.u[m.f[i]]=f2[i]+1e-5 if z2[i] else 0.
            m.u[e]=0.
            def sol(pre):
                h=m.model(); [h.setOptionValue(a,b) for a,b in (('output_flag',False),('threads',1),('mip_rel_gap',0.),('mip_abs_gap',1e-6),('presolve',pre))]; h.run(); return h.modelStatusToString(h.getModelStatus()),h.getInfo().objective_function_value
            st,v=sol('choose')
            if st!='Optimal': s_=sol('off'); print('with presolve:',st,'| without:',s_,'true',v2,kind,flush=True); pre+=s_[0]=='Optimal'; st,v=s_
            if st!='Optimal' or v<v2-1e-3 or val<v2-1e-3: bad2+=1; print('NOT CONTAINED',st,'model',v,'computed columns',val,'true',v2,kind,flush=True)
            else: dif.append(v-v2)
    print('CHECK mpbp_%s: true plans %d'%(n,k),kinds,'values %.1f to %.1f (below 7000: %d, below 4000: %d), largest violation of a plan %.1e'%(min(vs),max(vs),sum(v<7000 for v in vs),sum(v<4000 for v in vs),vm),'| (T,S) pairs %d, T %d to %d'%(len(set(TT)),min(TT)[0],max(TT)[0]),'patterns of tank 4: %d'%len(pats),'| models',nm,'row violated',bad,'bound violated',badb,'not contained',bad2,'(accepted only without presolve: %d)'%pre,'| model minus true value %.4f to %.4f'%(min(dif),max(dif)),flush=True); S.report()
