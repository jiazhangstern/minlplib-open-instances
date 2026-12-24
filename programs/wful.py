"""waterful2: pipe network design (8 nodes, 56 directed arcs, 7 diameters). Relaxation: flow of an arc split over the diameters v_d (=q*x_d), head loss sum r_d v_d^2/x_d (convex) by tangents 2t v-t^2 x; pump cost s*(H-H0) by planes on a range of s1; optional flow pieces per arc.
python wful.py seconds s1lo s1hi pieces"""
from nl import *; import os,highspy,time,collections,scipy.sparse as sp
INF=highspy.kHighsInf; P=read('waterful2'); LB,UB_=np.array(P.lb,float),np.array(P.ub,float); fp=lambda k:(dict(full_poly(P,k)),float(P.cl[k]),float(P.cu[k]))
r=np.zeros((56,7)); c=np.zeros((56,7)); qm=np.zeros((56,7)); ARC=[]; HI=lambda i:112+i if i<2 else 114+i
def load():
    global K2,D,MN,D0
    for a in range(56):
        d,_,_=fp(65+a); assert d.pop((56+a,))==1; r[a]=[-d.pop((181+7*a+e,)) for e in range(7)]; assert not d
        d,b0,b1=fp(291+a); assert d.pop((a,))==1 and b1==0; qm[a]=[-d.pop((181+7*a+e,)) for e in range(7)]; assert not d
        d,b0,b1=fp(235+a); assert d.pop((573+a,))==-1 and b0==b1==0 and all(d.pop((181+7*a+e,))==1 for e in range(7)) and not d
        d,b0,b1=fp(a); assert d.pop(tuple(sorted((a,a,56+a))))==-1 and d.pop((122+a,))==-1 and b0==b1==0; i=[q[0] for q,v in d.items() if v==1]; j=[q[0] for q,v in d.items() if v==-1]; assert len(i)==len(j)==1 and len(d)==2; nd={**{112:0,113:1},**{114+k:k for k in range(2,8)}}; ARC.append((nd[i[0]],nd[j[0]]))
        d,b0,b1=fp(121+a); assert d=={(122+a,):1.,(573+a,):12.} and b1==12; d,b0,b1=fp(177+a); assert d=={(122+a,):1.,(573+a,):-12.} and b0==-12
    d,_,_=fp(233); assert d.pop((179,))==1; c[:]=np.array([-d.pop((181+k,)) for k in range(392)]).reshape(56,7); assert not d; D=np.zeros(8)
    for i in range(8):
        d,b0,b1=fp(57+i); assert b0==b1; D[i]=b0
        for a,(u,w) in enumerate(ARC):
            v=d.pop((a,),0); assert v==(1 if w==i else -1 if u==i else 0)
        if i<2: assert d.pop((114+i,))==1
        assert not d
    MN=[]
    for k in range(375,383): d,b0,b1=fp(k); assert b0==2 and set(d.values())=={1.}; MN.append(sorted(q[0]-573 for q in d))
    P2=set()
    for k in range(347,375): d,b0,b1=fp(k); assert b1==1 and set(d.values())=={1.}; P2.add(frozenset(ARC[q[0]-573] for q in d))
    assert P2=={frozenset((ARC[a],ARC[a][::-1])) for a in range(56)}
load()
Q1=(LB[114],UB_[114]); Q2=(LB[115],UB_[115]); TD=D.sum()                                 # source flows s1+s2=total demand
def model(s1,qr=None,TG=None,hcap=None,ub=None,tx=None,CT=int(os.environ.get('CT','0'))):
    """s1: range of the first source; qr: {arc:[breakpoints]} flow pieces; variables in blocks"""
    n=0; L=[];U=[];C=[];I=[]; idx={}
    def var(k,l,u,cst=0.,it=False): idx[k]=len(L); L.append(l);U.append(u);C.append(cst);I.append(it); return idx[k]
    rows=[]; row=lambda d,a,b: rows.append((d,a,b)); hcap=hcap or [60.]*8; TG=TG if TG is not None else np.r_[.004,.01,.02,.04,.07,np.arange(.1,2.01,.1)]
    s=[var('s1',max(s1[0],Q1[0]),min(s1[1],Q1[1]),10*.2),var('s2',Q2[0],min(Q2[1],TD),10*.17)]; row({s[0]:1.,s[1]:1.},TD,TD); H0=(6.5,3.25); H=[var(('H',i),max(LB[HI(i)],-INF),min(UB_[HI(i)],hcap[i])) for i in range(8)]
    for i in (0,1):                                                         # pump cost 10.2*s*(H-H0): two lower planes
        w=var(('p',i),0,INF,10.2); a,b=(L[s[i]],U[s[i]]) if i==0 else (max(Q2[0],TD-U[s[0]]),min(Q2[1],TD-L[s[0]])); hm=hcap[i]-H0[i]; row({w:1.,H[i]:-a,s[i]:-0.},-a*H0[i],INF); row({w:1.,H[i]:-b,s[i]:-hm},-b*H0[i]-b*hm,INF)
    for a,(i,j) in enumerate(ARC):
        z=var(('z',a),0,1,0,True); h=var(('h',a),0,12); br=(qr or {}).get(a,[0.,float(qm[a].max())]); PC=list(zip(br[:-1],br[1:])); dh={h:-1.}; dz={z:-1.}; dq={}
        for p,(lo,hi) in enumerate(PC):
            zp=z if len(PC)==1 else var(('zp',a,p),0,1,0,True)
            if len(PC)>1: dz[zp]=1.
            sx={zp:-1.}; vm={}; vx=[]
            for e in range(7):
                x=var(('x',a,p,e),0,1,c[a,e]); v=var(('v',a,p,e),0,hi); g=var(('g',a,p,e),0,12); sx[x]=1.; dh[g]=1.; dq[v]=1.; vm[v]=1.; vm[x]=-qm[a,e]; row({v:1.,x:-hi},-INF,0.); (row({v:1.,x:-lo},0.,INF) if lo>0 else 0)
                ts=sorted(set([q for q in TG if lo<=q<=hi]+([lo] if lo>0 else [])+[hi]+[q for q in (tx or {}).get(a,[]) if lo<=q<=hi]))
                if CT: vx.append((v,x,e))
                else:
                    for t in ts: row({g:1.,v:-2*t*r[a,e],x:t*t*r[a,e]},0.,INF)
            if CT:                                                                # one tangent for the whole pipe: loss of piece p >= sum_e r_e(2t v_e-t^2 x_e)
                gp=idx['g',a,p,0]
                for t in ts: d={gp:1.}; [d.update({v:-2*t*r[a,e],x:t*t*r[a,e]}) for v,x,e in vx]; row(d,0.,INF)
            row(sx,0.,0.); row(vm,-INF,0.)
        if len(PC)>1: row(dz,0.,0.)
        row(dh,-INF,0.); idx['q',a]=dq; row({h:1.,z:-12.},-INF,0.); row({H[i]:1.,H[j]:-1.,h:-1.,z:-12.},-12.,INF); row({H[i]:1.,H[j]:-1.,h:-1.,z:12.},-INF,12.)
        if i<j: row({H[i]:1.,H[j]:-1.},-12.,12.); row({z:1.,('z',a):0} if 0 else {z:1.},-INF,1.)
    for a,(i,j) in enumerate(ARC):
        if i<j: b=ARC.index((j,i)); row({idx['z',a]:1.,idx['z',b]:1.},-INF,1.)
    for i in range(8):
        d={}; 
        for a,(u,w) in enumerate(ARC):
            if i in (u,w):
                for v in idx['q',a]: d[v]=1. if w==i else -1.
        if i<2: d[s[i]]=1.
        row(d,D[i],D[i])
    for i in range(2,8): row({idx['z',a]:1. for a,(u,w) in enumerate(ARC) if w==i},1.,INF)          # demand nodes have an inflow, so at least one incoming pipe
    for S in MN: row({idx['z',a]:1. for a in S},2.,INF)
    for b in range(1,64):                                                   # set rows: every group of demand nodes needs enough incoming pipes for its demand (2.0 is the largest capacity)
        for ex in ((),(0,),(1,)):
            T_=set(i+2 for i in range(6) if b>>i&1)|set(ex); D_=sum(D[i] for i in T_ if i>1)-(U[s[0]] if 0 in ex else 0)-(min(Q2[1],TD-L[s[0]]) if 1 in ex else 0)
            if D_>1e-9: row({idx['z',a]:1. for a,(u,w) in enumerate(ARC) if w in T_ and u not in T_},float(np.ceil(D_/2-1e-9)),INF)
    A=sp.csr_matrix((np.array([v for d,_,_ in rows for v in d.values()]),np.array([k for d,_,_ in rows for k in d]),np.cumsum([0]+[len(d) for d,_,_ in rows])),shape=(len(rows),len(L))); return idx,np.array(L,float),np.array(U,float),np.array(C,float),np.array(I),A,np.array([q[1] for q in rows],float),np.array([q[2] for q in rows],float)
def highs(M,mip=True,tl=60.,gap=1e-4,log=False):
    idx,L,U,C,I,A,a,b=M; h=highspy.Highs(); h.setOptionValue('output_flag',log); h.setOptionValue('threads',1); lp=highspy.HighsLp(); lp.num_col_=len(L); lp.num_row_=len(a); lp.col_cost_=C; lp.col_lower_=L; lp.col_upper_=U; lp.row_lower_=a; lp.row_upper_=b; lp.a_matrix_.format_=highspy.MatrixFormat.kRowwise; lp.a_matrix_.start_=A.indptr; lp.a_matrix_.index_=A.indices; lp.a_matrix_.value_=A.data
    if mip: lp.integrality_=[highspy.HighsVarType.kInteger if q else highspy.HighsVarType.kContinuous for q in I]
    h.passModel(lp); h.setOptionValue('time_limit',tl); h.setOptionValue('mip_rel_gap',gap); return h
def embed(M,X):
    """values of the model variables for a solution X of the library model"""
    idx=M[0]; x=np.zeros(len(M[1])); x[idx['s1']]=X[114]; x[idx['s2']]=X[115]
    for i in range(8): x[idx['H',i]]=X[HI(i)]
    for i in (0,1): x[idx['p',i]]=X[114+i]*(X[112+i]-(6.5,3.25)[i])
    for k,j in idx.items():
        if isinstance(k,tuple) and k[0]=='z': x[j]=round(X[573+k[1]])
        if isinstance(k,tuple) and k[0]=='h': x[j]=X[k[1]]**2*X[56+k[1]]
    zp={k[1]:[q for q in idx if isinstance(q,tuple) and q[0]=='zp' and q[1]==k[1]] for k in idx if isinstance(k,tuple) and k[0]=='zp'}
    for a in range(56):
        ps=sorted({k[2] for k in idx if isinstance(k,tuple) and k[0]=='x' and k[1]==a}); q=X[a]; p=0
        if len(ps)>1: hi=[M[2][idx['v',a,p_,0]] for p_ in ps]; p=int(np.searchsorted(hi,q-1e-12)); x[idx['zp',a,p]]=round(X[573+a])
        for e in range(7): y=X[181+7*a+e]; x[idx['x',a,p,e]]=y; x[idx['v',a,p,e]]=q*y; x[idx['g',a,p,e]]=r[a,e]*q*q*y
        if int(os.environ.get('CT','0')): x[idx['g',a,p,0]]=sum(r[a,e]*q*q*X[181+7*a+e] for e in range(7)); [x.__setitem__(idx['g',a,p,e],0.) for e in range(1,7)]      # shared tangent: the whole loss sits in the first variable
    return x
if __name__=='__main__':
    TL,a,b=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]); np_=int(sys.argv[4]) if len(sys.argv)>4 else 1; qr={k:list(np.linspace(0,1,np_+1)**1.6*qm[k].max()) for k in range(56)} if np_>1 else None; M=model((a,b),qr); print('s1',Q1,'s2',Q2,'demand %.4f'%TD,'variables',len(M[1]),'binaries',int(M[4].sum()),'rows',len(M[6]))
    for d in readsol('waterful2').values():
        X=np.array(solx(P,d),float); x=embed(M,X); q=M[5]@x; v=max((M[6]-q).max(),(q-M[7]).max(),(M[1]-x).max(),(x-M[2]).max()); print('  listed',round(objective(P,X),4),'viol %.1e'%violation(P,X),'value in this model %.4f'%(M[3]@x),'violation %.1e'%v,'s1 %.4f'%X[114],'arcs',int(round(X[573:].sum())))
    h=highs(M,False); t=time.time(); h.run(); print('LP %.4f'%h.getInfo().objective_function_value,'%.1fs'%(time.time()-t),flush=True); h=highs(M,True,TL); t=time.time(); h.run(); i=h.getInfo(); print('MIP value %.4f bound %.4f'%(i.objective_function_value,i.mip_dual_bound),'nodes',i.mip_node_count,'%.0fs'%(time.time()-t))
