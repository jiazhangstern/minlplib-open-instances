"""dosemin3d parser and position-mixture LP relaxation (every shot may be split over a grid of positions)"""
import re,numpy as np,time; from scipy.special import ndtr
t=open('data/minlplib/x_gms/dosemin3d.gms').read(); i=t.index(';',t.index('Variables')); t2=t[i:t.index('* set')]; parts=re.split(r'\n\s*\n?e(\d+)\.\.',t2); E={int(parts[i]):re.sub(r'\s+','',parts[i+1]) for i in range(1,len(parts)-1,2)}
N=r'(-?[\d.]+(?:[eE][-+]?\d+)?)'
sq=r'sqr\(\('+N+r'\)\+'+N+r'\*x(\d+)\)'; sx=r'sqr\(\('+N+r'\)\+x(\d+)\)'
er=r'errorf\(\('+N+r'\)\+'+N+r'\*sqrt\('+N+r'\+'+sx+r'\+'+sq+r'\+'+sq+r'\)\)'
T=re.compile(r'\('+N+r'\+\('+N+r'\*'+er+r'\)-'+N+r'\*'+er+r'\)\*x(\d+)'); O=[k for k in E if E[k].endswith('=E=0;') and k!=1]; D=[]; 
for k in O:
    M=T.findall(E[k])
    if not M: print('other equality',k,E[k][:200]); continue
    D.append((k,M))
print('dose rows',len(D),'terms per row',{len(M) for _,M in D}); k,M=D[0]; print(M[0]); print(M[1]); rest=T.sub('@',E[k]); print(rest[:200]); ty={}
for k,M in D:
    for m in M: ty.setdefault((m[0],m[1],m[2],m[3],m[4],m[7],m[10],m[13],m[14],m[15]) if False else (m[0],m[1],m[2],m[3],m[4]),set()).add(int(m[-1]))
for q,v in ty.items(): print(q,sorted(v))
r=E[493]; print(re.findall(r'x493[^,]{0,30}|-[\d.]+\*x49[4-6]',r)[:4]); print([ (k,E[k][:120],E[k][-60:]) for k in E if len(E[k])<4000 and 'x493' in E[k]][:3]); print([(k,E[k][:300]) for k in (494,)]); print(E[495][:200],E[495][-300:])
import highspy,sys
c0=[float(x) for x in re.findall(N+r'\*x494',E[495 if False else 493])]; CA,CB=52.8275134408581,244.563415022846
P0=np.array([[float(M[0][5]),float(M[0][7]),float(M[0][10])] for _,M in D]); P1=np.array([[float(M[0][17]),float(M[0][19]),float(M[0][22])] for _,M in D]); PB0=np.array([[float(M[1][5]),float(M[1][7]),float(M[1][10])] for _,M in D]); PB1=np.array([[float(M[1][17]),float(M[1][19]),float(M[1][22])] for _,M in D]); s0=np.array([1,float(M[0][8]),float(M[0][11])]); s1=np.array([1,float(M[0][20]),float(M[0][23])]); m0=M
for _,M in D:
    for i in (0,2,4): assert M[i][:5]==m0[0][:5] and M[i][13:16]==m0[0][13:16]
def dose(ty,pos):
    m=m0[ty]; q0,q1=(P0,P1) if ty==0 else (PB0,PB1); a0=np.array([1,float(m[8]),float(m[11])]); a1=np.array([1,float(m[20]),float(m[23])]); r0=np.sqrt(.001+((pos[:,None,:]*a0+q0[None])**2).sum(2)); r1=np.sqrt(.001+((pos[:,None,:]*a1+q1[None])**2).sum(2)); return float(m[0])+float(m[1])*ndtr(float(m[2])+float(m[3])*r0)-float(m[13])*ndtr(float(m[14])+float(m[15])*r1)
t0=time.time(); st=float(sys.argv[1]) if len(sys.argv)>1 else 3.; g=np.array([[a,b,c] for a in np.arange(78,102.1,st) for b in np.arange(57,79.1,st*.8) for c in np.arange(98,119.1,st)]); A=np.r_[dose(0,g),dose(1,g)]; A=np.maximum(A,0); n0=len(g); cost=np.r_[np.full(n0,CA),np.full(n0,CB)]; print('columns',A.shape,'max dose',A.max(),'shot in-target share',(A.sum(1)/cost).max())
import scipy.optimize as so,scipy.sparse as sp
n=len(A); I=sp.identity(491); one=np.ones(n)
Aub=sp.vstack([sp.hstack([-sp.csr_matrix(A.T),-I]),sp.hstack([sp.csr_matrix(A.T),sp.csr_matrix((491,491))]),sp.csr_matrix(np.r_[cost-A.sum(1),np.zeros(491)]),sp.csr_matrix(np.r_[np.ones(n0),np.zeros(n0+491)]),sp.csr_matrix(np.r_[np.zeros(n0),np.ones(n0),np.zeros(491)]),sp.csr_matrix(np.r_[one,np.zeros(491)])]).tocsr(); b=np.r_[-np.ones(491),2*np.ones(491),0,6.4,6.4,11.2]
r=so.linprog(np.r_[np.zeros(n),np.ones(491)],A_ub=Aub,b_ub=b,bounds=(0,None),method='highs',options=dict(time_limit=60)); print('mixture LP value',r.fun,r.status,'%.0fs'%(time.time()-t0)); 
if r.status==0: z=r.x[:n]; print('support',(z>1e-6).sum(),'A total',z[:n0].sum(),'B total',z[n0:].sum())
print('conformity row',re.findall(r'-[\d.]+\*x494',E[493]) if 493 in E else '', 'x1 coefficient', E[493][:12])
