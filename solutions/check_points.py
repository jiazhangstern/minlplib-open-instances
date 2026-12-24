"""Check the feasible points of this repository against the original MINLPLib models.

  pip install casadi numpy
  python check_points.py NL_DIR [instance ...]

NL_DIR holds the .nl files and the .col files (variable names) from https://www.minlplib.org.
The models are read with CasADi, not with the code that produced the results.
Writes points_check.csv: objective, claimed value, largest absolute violation."""
import sys,os,csv,math,tempfile,collections
import numpy as np, casadi as ca
here=os.path.dirname(os.path.abspath(__file__)); nldir=sys.argv[1]
claims={r['instance']:r for r in csv.DictReader(open(here+'/claims.csv'))}
names=sys.argv[2:] or sorted(f[:-4] for f in os.listdir(here+'/points') if f.endswith('.sol'))
def load(b,path):
    """CasADi does not read suffixes. Remove them from a copy and return the special ordered sets they define."""
    L=open(path,errors='replace').read().split('\n'); out=L[:10]; suf={}; i=10
    while i<len(L):
        s=L[i].split()
        if L[i][:1]=='S' and len(s)>=3 and s[0][1:].isdigit() and s[1].isdigit():
            k=int(s[1]); suf[int(s[0][1:])&3,s[2]]={int(a.split()[0]):float(a.split()[1]) for a in L[i+1:i+1+k]}; i+=1+k
        else: out.append(L[i]); i+=1
    if not suf: b.import_nl(path); return []
    if set(suf)!={(0,'sosno'),(0,'ref')}: raise ValueError('unknown suffixes %s'%sorted(suf))
    with tempfile.TemporaryDirectory() as t:
        p=os.path.join(t,'m.nl'); open(p,'w').write('\n'.join(out)); b.import_nl(p)
    G=collections.defaultdict(list)
    for j,s in suf[0,'sosno'].items():
        if s: G[s].append((suf[0,'ref'].get(j,0.),j))
    return [(1 if s>0 else 2,[j for _,j in sorted(g)]) for s,g in G.items()]
def sosviol(sets,v):
    """Largest entry outside the best single variable (type 1) or adjacent pair (type 2)."""
    w=0.
    for k,J in sets:
        a=np.abs(v[J]); w=max(w,min(max([0.,*a[:i],*a[i+k:]]) for i in range(max(1,len(J)-k+1))))
    return float(w)
def one(n):
    c=claims.get(n)
    try:
        b=ca.NlpBuilder(); sos=load(b,os.path.join(nldir,n+'.nl'))
        x=ca.vertcat(*b.x); f=ca.Function('f',[x],[b.f,ca.vertcat(*b.g)])
        col=[l.strip() for l in open(os.path.join(nldir,n+'.col'))][:x.numel()]
        d={}
        for l in open(here+'/points/'+n+'.sol'):
            s=l.split()
            if len(s)>=2 and s[0][0] not in '#=':
                try: d[s[0]]=float(s[1])
                except ValueError: pass
        v=np.array([d.get(k,0.) for k in col]); fv,g=f(v); fv=float(fv)*(-1 if c and c['sense']=='max' else 1);   # CasADi minimises
        g=np.array(g).ravel()
        viol=max([0.]+[float(np.max(a)) for a in (np.array(b.x_lb)-v,v-np.array(b.x_ub),np.array(b.g_lb)-g,g-np.array(b.g_ub)) if a.size])
        viol=max(viol,sosviol(sos,v))
        disc=np.array(b.discrete,dtype=bool)
        if disc.any(): viol=max(viol,float(np.abs(v[disc]-np.round(v[disc])).max()))
        p=float(c['our_primal']) if c and c['our_primal'] else math.nan
        ok=viol<=1e-6 and abs(fv-p)<=1e-6*max(1,abs(p))
        st='ok' if ok else 'DIFFERS'
    except Exception as e: fv=p=viol=math.nan; st='not read: '+str(e).strip().split('\n')[-1][:80]
    return [n,repr(fv),repr(p),'%.1e'%viol,st]
if __name__=='__main__':
    from multiprocessing import Pool
    with Pool(4) as pool: out=pool.map(one,names,chunksize=1)
    for r in out:
        if r[4]!='ok': print(*r)
    csv.writer(open(here+'/points_check.csv','w')).writerows([['instance','objective','claimed','max_violation','status']]+out)
    print(sum(r[4]=='ok' for r in out),'of',len(out),'points confirmed')
