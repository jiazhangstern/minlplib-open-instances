"""extract reload structure: work/nuc/NAME.pkl and .txt.  python nucx.py NAME"""
import sys,pickle,os; sys.path[:0]=['prior/scripts','work','.']
import nuclear as N; from show import *; import numpy as np
def extract(nm):
    A=N.analyse(nm,False); P=A['P']; I=set(P.int); last=A['last']; n=len(last); steps=A['steps']; T=len(steps); pr=A['pr']; KT=[pr[r] for r in last]; ixK={v:i for i,v in enumerate(KT)}
    # order the time steps: burn rows link K_t+1 -> (K_t,R_t)
    nxt={}
    for k,t,nz in A['burn']:
        c,v=[(c,v) for c,v in t if len(v)==2][0]; kv=[v for c,v in t if len(v)==1][0][0]; r=[a for a in v if a!=kv][0]; nxt[list(nz)[0]]=(kv,r,float(c)); al=float(c)
        assert abs(float(c)-al)<1e-15 and list(nz.values())==[1.]
    Rk={K:r for r,K in pr.items()}; ch=[]
    for i,v in enumerate(KT):
        c=[v]
        while c[-1] in nxt: a,r,_=nxt[c[-1]]; assert Rk[a]==r; c.append(a)
        assert len(c)==T; ch.append(c[::-1])
    K=[[ch[i][t] for i in range(n)] for t in range(T)]; R=[[Rk[ch[i][t]] for i in range(n)] for t in range(T)]; keff=[A['R'][R[t][0]][0] for t in range(T)]; assert all(A['R'][R[t][i]][0]==keff[t] for t in range(T) for i in range(n)); assert keff[-1]==A['kT']
    alpha=[v[2] for v in nxt.values()]; assert max(alpha)-min(alpha)<1e-15; G=A['G']; w=np.array([float(A['w'][r]) for r in last]); D=dict(nm=nm,n=n,T=T,alpha=alpha[0],f=A['f'],G=G,w=w,K=K,R=R,keff=keff)
    # same G in every step
    for t in range(T):
        rx={r:i for i,r in enumerate(R[t])}
        for i,r in enumerate(R[t]):
            row=np.zeros(n)
            for c,v in A['R'][r][2]:
                if c==-1 and keff[t] in v: continue
                j=[a for a in v if a in rx][0]; assert K[t][rx[j]] in v; row[rx[j]]+=float(c)
            assert abs(row-G[i]).max()<1e-15
    K1=K[0]; x1={v:i for i,v in enumerate(K1)}; eq=[(k,t,nz) for k,t,nz in A['rest'] if len(set(nz)&set(x1))==1 and P.cl[k]==P.cu[k]==0]; assert len(eq)==n
    alias={}
    for k,t,nz in A['rest']:
        if not t and len(nz)==2 and P.cl[k]==P.cu[k]==0 and set(nz.values())=={1.,-1.}:
            a,b=nz; 
            if (a in I)!=(b in I): alias[a if b in I else b]=b if b in I else a
    al=lambda v:alias.get(v,v)
    theta={}
    for k,t,nz in A['rest']:
        if t and len(nz)==1 and list(nz.values())==[1.] and P.cl[k]==P.cu[k]==0 and all(set(v)&set(KT) for _,v in t): theta[list(nz)[0]]={al([a for a in v if a not in ixK][0]):(ixK[[a for a in v if a in ixK][0]],-float(c)) for c,v in t}
    if theta and not set(theta)&set(x1): # trajectory type: slots
        X={}    # binary -> (node, own slot); slot identified by theta var, last ages by the pair partner
        node={} ; fresh={}; prev={}; Kf=set()
        for k,t,nz in eq:
            i=x1[(set(nz)&set(x1)).pop()]
            for j,c in nz.items():
                if j in x1: continue
                fresh.setdefault(i,[]).append(al(j)); Kf.add(-c)
            for c,v in t: th=[a for a in v if a in theta][0]; x=al([a for a in v if a not in theta][0]); assert c==-1; prev[x]=(i,th)
        slotof={}
        for th,d in theta.items():
            for x,(i,ww) in d.items(): slotof[x]=(i,th); assert abs(ww-w[i])<1e-12
        # binaries of the last age have no theta: group by predecessor theta
        slots=list(theta); pred={}
        for x in I:
            i,s=slotof.get(x,(None,None))
            if s is None: i,th=prev[x]; s=('end',th); slotof[x]=(i,s); 
            if s not in slots: slots.append(s)
            p=prev[x][1] if x in prev else -1; assert pred.setdefault(s,p)==p
            if p==-1: assert x in fresh[i]
        assert len(Kf)==1; D.update(type=1,Kf=Kf.pop(),slots=len(slots),pred=[-1 if pred[s]==-1 else slots.index(pred[s]) for s in slots],xv={(slotof[x][0],slots.index(slotof[x][1])):x for x in I}); assert len(D['xv'])==len(I)==n*len(slots)
    else:
        X={}; fr={}; Kf=set(); up={}; upK={}
        for k,t,nz in A['rest']:
            if not t and len(nz)==2 and P.cu[k]==0 and not np.isfinite(P.cl[k]):
                x=[j for j in nz if j in I]; z=[j for j in nz if j not in I]
                if len(x)==1 and nz[z[0]]==1: up[z[0]]=(x[0],-nz[x[0]])
                if len(z)==2: a=[j for j in z if nz[j]==1][0]; b=[j for j in z if nz[j]==-1][0]; upK[a]=b
        for k,t,nz in eq:
            i=x1[(set(nz)&set(x1)).pop()]
            for j,c in nz.items():
                if j in x1: continue
                if j in I: fr[i]=j; Kf.add(-c)
                else: X[i,ixK[upK[j]]]=up[j][0]; assert c==-1
            for c,v in t: q=[a for a in v if a in ixK][0]; X[i,ixK[q]]=[a for a in v if a!=q][0]; assert c==-1
        nf=[P.cu[k] for k,t,nz in A['rest'] if not t and P.cl[k]==P.cu[k] and set(nz)==set(fr.values())]; assert len(Kf)==len(nf)==1; D.update(type=0,Kf=Kf.pop(),nf=int(nf[0]),X=X,fr=fr); assert len(X)==n*n or print('   note: only',len(X),'of',n*n,'pairs')
    return D
def write(D):
    os.makedirs('work/nuc',exist_ok=True); pickle.dump(D,open('work/nuc/%s.pkl'%D['nm'],'wb'))
    with open('work/nuc/%s.txt'%D['nm'],'w') as f:
        f.write('%d %d %d %.17g %.17g %.17g\n'%(D['type'],D['n'],D['T'],D['alpha'],D['f'],D['Kf'])); f.write(' '.join('%.17g'%v for v in D['w'])+'\n')
        for r in D['G']: f.write(' '.join('%.17g'%v for v in r)+'\n')
        f.write('%d\n'%D['nf'] if D['type']==0 else '%d\n%s\n'%(D['slots'],' '.join(map(str,D['pred']))))
if __name__=='__main__':
    for nm in sys.argv[1:]: D=extract(nm); write(D); print(nm,'type',D['type'],'n',D['n'],'T',D['T'],'alpha',D['alpha'],'f',D['f'],'Kf',D['Kf'],'w',sorted(set(D['w'])),'pred',D.get('pred'),'nf',D.get('nf'),'nnz',int((D['G']>0).sum()),'sym',abs(D['G']-D['G'].T).max())
