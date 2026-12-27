from cls import *; from collections import defaultdict
def names():
    D={}; 
    for i,(k,r,c0) in enumerate(g.lin):
        for j,v in r.items(): D.setdefault(j,[]).append((i,v))
    N={}
    for f,o in own.items():
        a=[q for q in o if q[2]>0]; b=[q for q in o if q[2]<0]; r=[r for r in g.nodes if f in r[1]]
        if a and b: N[f]=('T%d>T%d'%(a[0][0],b[0][0]),o[0][1])
        elif a: N[f]=('T%d>D%d'%(a[0][0],1 if (D[f][0][0]>=81)==False else 2),o[0][1])
        else: up=[x[4][f] for x in r][0]; N[f]=('S%d>T%d'%(g.ci[up[1]],b[0][0]),o[0][1])
    return N
def swi():
    sw={}
    for k in g.rest:
        r={j:v for j,v in P.J[k].items() if v}; b=[j for j in r if j in g.B]; f=[j for j in r if j not in g.B]
        if len(b)==1 and len(f)==1 and P.cu[k]==0 and r[f[0]]>0: sw[f[0]]=b[0]
    return sw
if __name__=='__main__':
    N=names(); sw=swi()
    for fn in sys.argv[1:]:
        xs=np.load(fn); V={j:xs[ix[j]] for j in keep} if len(xs)==len(ix) else xs; T=defaultdict(list)
        for f in own:
            if V[f]>1e-6: T[N[f][0]].append((N[f][1],round(float(V[f]),3)))
        for f in sw:
            if f not in own and V[f]>1e-6: T['direct %.1f'%P.g[f]].append((0,round(float(V[f]),3)))
        print('==',fn,'value',sum(v*V[j] for j,v in P.g.items() if v)); print(' | '.join('%s %.3f %s'%(n,sum(a for _,a in T[n]),sorted(T[n])) for n in sorted(T)))
