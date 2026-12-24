"""reload pattern (+ optional lowering e_i of the arriving K, only for the linearised versions) -> verified full point of nuclearNN / NNa / NNb"""
import time
from nucsol import *; from wno import read
from nucrec import structure
def equil(G,a,T,pr,e=None,it=4000):
    n=len(pr); e=np.zeros(n) if e is None else e; K1=np.full(n,1.1); Pn=[np.ones(n)/n]*T
    for c in range(it):
        K=K1.copy(); KK=[];PP=[];kk=[]
        for t in range(T):
            w,V=np.linalg.eig(K[:,None]*G); j=np.argmax(w.real); p=np.abs(V[:,j].real); p/=p.sum()
            for _ in range(3): q=K*(G@p); s=q.sum(); p=q/s
            KK.append(K.copy());PP.append(p);kk.append(s)
            if t<T-1: K=K-a*p
        N=np.array([1.2 if j<0 else KK[-1][j]-e[i] for i,j in enumerate(pr)]); d=np.abs(N-K1).max(); K1=N
        if d<2e-14: break
    return np.array(KK),np.array(PP),np.array(kk)
def point(nm,pr,e=None,Gref=None):
    A=analyse(nm,False); P=A['P']; n=len(A['last']); steps=A['steps']; T=len(steps); G=A['G']; al={round(float(abs(c)),12) for _,t,nz in A['burn'] for c,v in t if len(v)==2}; a=al.pop()
    if Gref is not None: assert np.abs(G-Gref).max()<1e-12,'node order differs'
    K1v=set(A['pr'].values())-{j for _,t,nz in A['burn'] for j in nz}; nxt={}
    for _,t,nz in A['burn']:
        o=[v[0] for c,v in t if len(v)==1]; nxt.setdefault(o[0] if o else None,None); nxt[o[0]]=list(nz)[0]
    KK,PP,kk=equil(G,a,T,pr,e); x=np.zeros(len(P.vn)); I=set(P.int)
    rowof={}                                    # node index of every R through the balance matrices: order of each step follows the K chain
    Kn=[A['pr'][r] for r in A['last']]; prev={v:u for u,v in nxt.items()}; chain=[Kn]
    if any(k not in prev for k in Kn): prev={u:v for u,v in nxt.items()}
    for t in range(T-1): chain.append([prev[k] for k in chain[-1]])
    chain=chain[::-1]; assert set(chain[0])==K1v; R={k:r for r,k in A['pr'].items()}
    for t in range(T):
        for i in range(n): x[chain[t][i]]=KK[t,i]; x[R[chain[t][i]]]=PP[t,i]/KK[t,i]
        x[A['R'][R[chain[t][0]]][0]]=kk[t]
    KT={k:i for i,k in enumerate(chain[-1])}; ty=structure(nm)['type']; node={k:i for i,k in enumerate(chain[0])}
    eq=[(node[(set(nz)&K1v).pop()],t,nz) for k,t,nz in A['rest'] if len(set(nz)&K1v)==1 and P.cl[k]==P.cu[k]==0]
    if ty=='assign':
        for i,t,nz in eq:
            if pr[i]<0: x[[j for j in nz if j in I][0]]=1
            else: x[[[u for u in v if u not in KT][0] for c,v in t if any(u in KT and KT[u]==pr[i] for u in v)][0]]=1
    elif ty=='linearised':
        up={}; b={}
        for k,t,nz in A['rest']:
            if not t and len(nz)==2:
                z=[j for j,c in nz.items() if c==1][0]; o=[j for j,c in nz.items() if c<0][0]
                if o in KT: up[z]=KT[o]
                else: b[z]=o
        for i,t,nz in eq:
            if pr[i]<0: x[[j for j in nz if j in I][0]]=1
            else: z=[j for j in nz if j in up and up[j]==pr[i]][0]; x[z]=KK[0,i]; x[b[z]]=1
    else:
        cop={}
        for k,t,nz in A['rest']:
            if not t and len(nz)==2 and P.cl[k]==P.cu[k]==0 and set(nz.values())=={1.,-1.}: u,v=nz; cop[u]=v; cop[v]=u
        sl={}; th={}; use={}
        for k,t,nz in A['rest']:
            if t and len(nz)==1 and all(set(v)&set(KT) for _,v in t): th[list(nz)[0]]={KT[[u for u in v if u in KT][0]]:[u for u in v if u not in KT][0] for _,v in t}
        fr={}
        for i,t,nz in eq:
            for j in nz:
                if j in I: fr.setdefault(i,[]).append(j)
            for c,v in t: h=[u for u in v if u in th][0]; use.setdefault(h,{})[i]=[u for u in v if u!=h][0]
        ch=[]; suc={q:i for i,q in enumerate(pr) if q>=0}
        for i in range(n):
            if pr[i]<0:
                c=[i]
                while c[-1] in suc: c.append(suc[c[-1]])
                ch.append(c)
        # slots: a set of x variables indexed by node; the first slot of a chain is identified by the fresh binaries' column rows
        def setx(v): x[v]=1; 
        nameof=lambda D:frozenset(D.values()); nextslot={}
        for h,D in th.items(): nextslot[frozenset(D.values())]=(h,use[h])
        canon=lambda v:v if v in I else cop[v]
        prevs={frozenset(canon(v) for v in use[h].values()) for h in th}; first=[h for h,D in th.items() if frozenset(canon(v) for v in D.values()) not in prevs]; assert len(first)==len(ch)
        byc={frozenset(canon(v) for v in D.values()):h for h,D in th.items()}
        for c,h in zip(ch,first):
            D={i:canon(v) for i,v in th[h].items()}
            for pos,i in enumerate(c):
                x[D[i]]=1; h=byc.get(frozenset(D.values()))
                if h is None: assert pos==len(c)-1; break
                x[h]=KK[-1,i]; D={q:canon(v) for q,v in use[h].items()}
        for u,v in cop.items():
            if u in I and v not in I: x[v]=x[u]
    return P,x,kk[-1],G
if __name__=='__main__':
    nm=sys.argv[1]; pr=[int(v) for v in open(sys.argv[2]).read().split('PATTERN')[1].split('\n')[0].split()]; Gr=analyse(nm+'a',False)['G']
    for v in ('a','b',''):
        P,x,k,G=point(nm+v,pr,Gref=Gr); vi=violation(P,x); o=objective(P,x); print(nm+v,'k_T %.10f'%k,'objective %.10f'%o,'violation %.2e'%vi,flush=True)
        if vi<1e-9 and len(sys.argv)>3: d=json.load(open('results/ledger.json')) if os.path.exists('results/ledger.json') else {}; r=rec(nm+v,float(sys.argv[3]),'numeric-cert',sys.argv[4],x=list(x)); print('  recorded',r['new_primal'],r['new_dual'],r['relgap'])
