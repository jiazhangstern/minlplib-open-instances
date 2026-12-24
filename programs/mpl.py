"""multiplants_stg1*: data extraction, slot patterns, and the per-pattern relaxation"""
import sys,itertools,math,numpy as np; from nl import *
CFG={'multiplants_stg1':dict(K=11,D=33,t0=36,H=47,a0=49,U=2,S1=[0],S2=[1],y0=115),'multiplants_stg1a':dict(K=8,D=24,t0=27,H=35,a0=37,U=3,S1=[0,1],S2=[2],y0=109),'multiplants_stg1b':dict(K=9,D=27,t0=30,H=39,a0=41,U=3,S1=[0],S2=[1,2],y0=122)}
HC=0.00203; MC=0.1406
def data(nm):
    P=read(nm); C=CFG[nm]; K,U=C['K'],C['U']; Jd=lambda k:P.J[k] if isinstance(P.J[k],dict) else dict(P.J[k]); obj=Jd(0); y0=C['y0']; lin=[k for k in range(1,P.m) if P.con[k][0]=='n']
    # slot rows: time coefficients
    rate=np.zeros((U,3)); tt=np.zeros((U,3,3)); tc=np.zeros((U,3,3)); rows=[k for k in lin if any(j<y0 and v<0 and -v<.01 for j,v in Jd(k).items())]; assert len(rows)==U*K
    flow={}   # binary -> (from/to product index of family)
    fr=[k for k in lin if P.cl[k]==P.cu[k]==0 and all(j>=y0 for j in Jd(k))]; assert len(fr)==U*3*K
    amt={}; un={}; tr={}
    for i,k in enumerate(rows):
        u,s=divmod(i,K); J=Jd(k); A=sorted(j for j in J if j<y0 and j>C['H']); assert len(A)==3
        for p,j in enumerate(A): r=-1/J[j]; amt[j]=(u,p,s); assert rate[u,p]==0 or abs(rate[u,p]-r)<1e-6*r; rate[u,p]=r
        for j,v in J.items():
            if j>=y0: tr[j]=(u,s,-v,-obj.get(j,0)*(-1) if False else obj.get(j,0))
    # from / to
    F={};T_={}; sw={}
    for i,k in enumerate(fr):
        J=Jd(k); trs=[j for j in J if j in tr]; 
        for j in trs: (F if J[j]>0 else T_).setdefault(j,[]).append((i//K))
    return P,C,rate,tr,F,T_,amt,Jd,lin
if __name__=='__main__':
    for nm in CFG:
        P,C,rate,tr,F,T_,amt,Jd,lin=data(nm); print(nm,'rates',rate.round(1).tolist()); fam=sorted({F[j][0] for j in tr}); print(' families',fam,len(fam)); tab={}
        for j,(u,s,t,c) in tr.items(): tab.setdefault((F[j][0],T_[j][0]),set()).add((u,round(t,6),c))
        print(' ',{k:sorted(v) for k,v in sorted(tab.items())}); print('  objective: min/max',P.sense,'obj expr',P.obj, 'J row0',len(Jd(0)),'bounds row0',P.cl[0],P.cu[0])
        lim={}
        for k in lin:
            J=Jd(k)
            if len(J)==2 and P.cu[k]==0 and min(J.values())<-1e4: j=[a for a in J if a in amt][0]; lim.setdefault(amt[j][:2],set()).add(-min(J.values()))
        print('  amount limits',lim,'limit vs rate*Hmax',{k:round(rate[k]*P.ub[C['H']]) for k in lim},'H range',P.lb[C['H']],P.ub[C['H']]); print('  demand minima',[(k,Jd(k)) for k in lin if len(Jd(k))==2 and C['H'] in Jd(k)])
