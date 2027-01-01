"""the exclusions (probe.probe, probe.askq) tested with own true plans: with a target just below the value of a true plan no exclusion may contradict the plan, at any depth of its path of answers.
python work/own_excl.py SECONDS SEED STATE"""
src=open('work/own_plans.py').read().split("if __name__=='__main__':")[0]; exec(src)
from check_case import loadsol
L=[json.loads(l) for l in open(sys.argv[3])]; head=L[0]; tr={}
for r in L[1:]: tr.setdefault((r['T'][0],r['p']),[]).append(r)
f,z=loadsol(cm,'work/sol/mpbp_21.sol'); z=[int(round(v)) for v in z]; f=np.array(f,float); v0=obj(point(f,z)[0]); print('start value %.6f'%v0,flush=True); pool=[(v0,f,z)]; seen=set(); nx=wrong=np_=nq=0
def contradict(ex,z,yv): return [e for e in ex if (z[e[1]] if e[0]=='z' else yv(e[1]))!=e[2]]
while time.time()-t0<tl:
    v,f,z=pool[rng.integers(len(pool))]; z=list(z)
    for _ in range(int(rng.integers(1,4))):
        i=int(rng.choice([i for i in range(n) if z[i]])); J=[j for j in range(n) if not z[j] and A[j][6]>=A[j][5] and ((A[j][1:3]==A[i][1:3] and abs(A[j][3]-A[i][3])<=2) or (A[j][1]==A[i][1] and A[j][3]==A[i][3]) or (A[j][2]==A[i][2] and A[j][3]==A[i][3]))]
        z[i]=0
        if J and rng.random()<.8: z[int(rng.choice(J))]=1
    if any(z[i] and z[j] for b in cm.B for t in range(cm.T) for i in cm.inA.get((b,t),[]) for j in cm.outA.get((b,t),[])): continue
    g=flows(z,np.array([f[i] if f[i]>0 else 5. if z[i] else 0. for i in range(n)]),6)
    if not g: continue
    if g[0]>11000: pool.append((g[0],g[1],z)); pool=pool[-40:]
    f,z,_=canon(g[1],z); x,H_=point(f,z); T=sum(z)
    if x is None or viol(x)>1.5e-7: continue
    v2=obj(x); key=(T,round(v2,3))
    if key in seen: continue
    seen.add(key); yv=lambda k:int(any(z[i] for i in cm.inA.get(tuple(k),[]))); p=''; path=[]; TT=min((t for t,_ in tr),key=lambda t:abs(t-T))
    while True:          # the questions of the tree of the nearest number of transfers, answered by this plan
        a=[r['ask'] for r in tr.get((TT,p),[]) if r.get('ask')]
        if not a: a=[w[len(p):].split()[0].split('=')[0] for t_,w in tr if t_==TT and w.startswith(p+(' ' if p else '')) and w!=p][:1]          # a pass whose file holds only the end parts: the question is read from the names of the parts below
        if not a: break
        k=X.parse(a[-1]+'=0')[0][0]; p=(p+' %s=%d'%(a[-1],answer(k,f,z,H_))).strip(); path.append((p,tr.get((TT,p),[{}])[-1].get('vv','')))
    if not path: continue
    ps=[q for q in path if not q[0].split()[-1][0] in 'ER']; q_,vv=(path[-1-int(rng.integers(min(4,len(path))))] if os.environ.get('DEEP') else ps[int(rng.integers(len(ps)))] if ps and rng.random()<.8 else path[-1]); An=X.parse(q_); cut=v2-.02
    fx,b,G=probe.probe(cm,[T,T],An,cut,limit=8.); np_+=1; nx+=len(fx); w=contradict(fx,z,yv)
    if b<v2-1e-3: w.append(('bound below the plan',b,v2))
    if os.environ.get('DEEP') or rng.random()<.5:
        bq,k,g2,more,_=probe.askq(cm,[T,T],An,head['levels'][0].split('|'),X.vvd(vv),fx,cut,limit=10.); nq+=len(more); w+=contradict(more,z,yv)
        if bq<v2-1e-3: w.append(('bound with quality below the plan',bq,v2))
    if w: wrong+=1; print('WRONG',T,v2,q_,w[:5],flush=True)
assert np_>0,'no plan tested'
print('REVIEW EXCLUSIONS',sys.argv[3],'seed',seed,'plans',np_,'exclusions',nx,'with quality',nq,'plans contradicted',wrong,'%.0fs'%(time.time()-t0))
