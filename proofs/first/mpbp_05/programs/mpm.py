"""commodity (source-based) reformulation of mpbp_*: data extraction"""
from mp import *; import numpy as np
def data(nm):
    N=net(parse(nm)); P=N.P; flows=sorted(N.fb); D=Net(); D.N=N; D.P=P; D.name=nm; D.T=len(N.chains[0]); assert all(len(c)==D.T for c in N.chains)
    F=set(flows); kind=[]
    for g,c in enumerate(N.chains):
        S=set(c); fin=any(N.head[j] in S for j in flows if j in N.head); fout=any(N.tail[j] in S for j in flows if j in N.tail); kind.append('B' if fin and fout else 'S' if fout else 'D')
    D.kind=kind; D.S=[g for g,k in enumerate(kind) if k=='S']; D.B=[g for g,k in enumerate(kind) if k=='B']; D.D=[g for g,k in enumerate(kind) if k=='D']
    D.arcs=[]   # (var, from, to, t, bin, lo, up)
    for j in flows:
        a,b=N.tail[j],N.head[j]; assert N.time[a]==N.time[b]; assert N.lo[j][0]==N.up[j][0]==N.fb[j]
        D.arcs.append((j,N.node[a],N.node[b],N.time[a],N.fb[j],N.lo[j][1],min(N.up[j][1],P.ub[j])))
    D.inv={}; D.ext={}
    for j in N.tail:
        if j in F: continue
        a=N.tail[j]; key=(N.node[a],N.time[a])
        if j in N.head: assert key not in D.inv; D.inv[key]=j
        else: D.ext.setdefault(key,[]).append(j)
    D.sup={(N.node[i],N.time[i]):P.cl[k] for i,k in enumerate(N.bal)}
    # last-period inventory: for S and B a single external variable; for D both the inventory and the delivery
    # qualities: rows  sum c*C*flow/inv = linear supply flows
    D.C={}; D.qv=[]; Cof={}
    invvar={}
    for key,j in D.inv.items(): invvar[j]=key
    for key,js in D.ext.items():
        if kind[key[0]]=='B': assert len(js)==1; invvar[js[0]]=key; D.inv[key]=js[0]
        if kind[key[0]]=='S': assert len(js)==1; invvar[js[0]]=key; D.inv[key]=js[0]
    D.invvar=invvar; tm={}
    A={a[0]:a for a in D.arcs}; q_of={}; rows=[]
    allinv=set(j for j,k in invvar.items() if kind[k[0]]=='B'); D.rowinfo=[]
    for k,acc,r,l,u in N.qual:
        assert l==u==0
        own=None; terms=[]
        for (i,j),c in acc.items():
            if i in allinv or i in A: i,j=j,i
            assert (j in allinv or j in A) and not (i in allinv or i in A),(k,i,j)
            terms.append((i,j,c))        # C var, flow/inv var, coef
        D.rowinfo.append((k,terms,r))
    # C var -> (blend,time) via product with inventory having coefficient +1
    for k,terms,r in D.rowinfo:
        pos=[(i,j) for i,j,c in terms if j in allinv and c==1]; assert len(pos)==1; i,j=pos[0]; Cof.setdefault(i,invvar[j]); assert Cof[i]==invvar[j]
    # quality index: chains through rows
    par={}
    def fd(a):
        while par.setdefault(a,a)!=a: a=par[a]
        return a
    for k,terms,r in D.rowinfo:
        cs=[i for i,_,_ in terms]
        for c in cs[1:]: par[fd(c)]=fd(cs[0])
    roots=sorted({fd(c) for c in Cof}); D.nq=len(roots); D.Cof={c:(roots.index(fd(c)),)+Cof[c] for c in Cof}; D.Cvar={v:c for c,v in D.Cof.items()}
    D.qs=np.full((D.nq,len(D.S)),np.nan)
    for k,terms,r in D.rowinfo:
        b_t=[Cof[i] for i,j,c in terms if j in allinv and c==1][0]; q=[D.Cof[i][0] for i,j,c in terms][0]; b,t=b_t
        exp={}
        for i,j,c in terms: exp[(D.Cof[i][1:],j)]=c; assert D.Cof[i][0]==q
        want={((b,t),D.inv[b,t]):1.}
        if t>0: want[((b,t-1),D.inv[b,t-1])]=-1.
        lw={}
        for a in D.arcs:
            if a[3]!=t: continue
            if a[1]==b and t>0: want[((b,t-1),a[0])]=1.
            if a[2]==b:
                if kind[a[1]]=='S': lw[a[0]]=a[1]
                elif t>0: want[((a[1],t-1),a[0])]=-1.
        assert want==exp,(k,b,t,want,exp)
        for j,s_ in lw.items():
            v=-r.get(j,0.); si=D.S.index(s_); assert np.isnan(D.qs[q,si]) or D.qs[q,si]==v,(q,si,v,D.qs[q,si]); D.qs[q,si]=v
        assert set(r)<=set(lw)
    # demand quality limits from cbin rows: C + M b <= u+M ; -C + M b <= M - l
    D.lim={}; bin2arc={a[4]:a for a in D.arcs}
    for k,j,c,b,d,u in N.cbin:
        a=bin2arc[b]; q,bb,t=D.Cof[j]; assert kind[a[2]]=='D' and a[1]==bb and t==a[3]-1,(a,bb,t); v=(u-d)
        if c==1: D.lim.setdefault((a[2],q,'u'),set()).add(round(v,9))
        else: assert c==-1; D.lim.setdefault((a[2],q,'l'),set()).add(round(-v,9))
    assert all(len(v)==1 for v in D.lim.values()),D.lim; D.lim={k:min(v) for k,v in D.lim.items()}
    # exclusivity completeness
    E=set(N.ex); W=set()
    for b in D.B:
        for t in range(D.T):
            I=[a[4] for a in D.arcs if a[2]==b and a[3]==t]; O=[a[4] for a in D.arcs if a[1]==b and a[3]==t]
            for x in I:
                for y in O: W.add(tuple(sorted((x,y))))
    D.exok=(E==W); D.exsub=E<=W; return D
if __name__=='__main__':
    for nm in sys.argv[1:]:
        D=data(nm); P=D.P
        print(nm,'excl complete',D.exok,D.exsub,'supply q',D.qs.tolist(),'lim',{(D.D.index(k[0]),k[1],k[2]):v for k,v in D.lim.items()})
        print('   supply',[[D.sup[s_,t] for t in range(D.T)] for s_ in D.S],'initial B',[D.sup[b,0] for b in D.B],'supply inv ub',{P.ub[D.inv[s_,t]] for s_ in D.S for t in range(D.T)})
        dm=[[[(P.lb[j],P.ub[j],P.g.get(j,0)) for j in D.ext.get((d,t),[])] for t in range(D.T)] for d in D.D]
        dl=[]
        for d in D.D: dl.append([sum(P.lb[j] for j in D.ext.get((d,t),[])) for t in range(D.T)])
        print('   demand lb',dl,'D inv ub',{P.ub[D.inv[d,t]] for d in D.D for t in range(D.T) if (d,t) in D.inv})
