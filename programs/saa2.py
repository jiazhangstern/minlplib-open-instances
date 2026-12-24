import sys,subprocess; from nl import *; from ledger import rec; import numpy as np
P=read('saa_2'); nz=lambda k:{j:c for j,c in P.J[k].items() if c}; W=list(range(3600,3605)); t_=3605; X=np.array(min([solx(P,z) for z in readsol('saa_2').values()],key=lambda x:objective(P,x)))
def factors(e):
    out=[]
    def w(u):
        if u[0]=='*': [w(b) for b in u[1:]]
        elif u[0]=='+':
            c=np.zeros(5); one=0.
            for b in u[1:]:
                if b[0]=='n': one+=float(b[1])
                elif b[0]=='*': assert b[1][0]=='n' and b[2][0]=='v'; c[b[2][1]-3600]+=float(b[1][1])
                elif b[0]=='v': c[b[1]-3600]+=1
                elif b[0]=='neg' and b[1][0]=='v': c[b[1][1]-3600]-=1
                elif b[0]=='neg' and b[1][0]=='*': c[b[1][2][1]-3600]-=float(b[1][1][1])
                else: raise ValueError(b)
            assert one==1; out.append(c)
        else: raise ValueError(u[0])
    w(e); return np.array(out)
G={}
for k in range(2000):
    e=P.con[k]; assert e[0]=='neg' and P.cl[k]==P.cu[k]==0; (v,c),=nz(k).items(); assert c==1; f=factors(e[1]); assert 1<=len(f)<=15,f.shape; f=np.vstack([f,np.zeros((15-len(f),5))]); G[v]=f
A=np.zeros((200,10,15,5)); q=np.zeros(10); prev=None
def bil(e):                                  # -((c + x_u + t)*x_g)
    assert e[0]=='neg' and e[1][0]=='*'; s,g=e[1][1],e[1][2]; c=[float(b[1]) for b in s[1:] if b[0]=='n']; v=sorted(b[1] for b in s[1:] if b[0]=='v'); assert len(c)==1 and len(v)==2 and t_ in v; v.remove(t_); return c[0],v[0],g[1]
nxt={}
for k in range(2000,3800): (y,c),=nz(k).items(); assert c==1; c0,u,g=bil(P.con[k]); nxt[u]=(y,-c0,g)
z2=[k for k in range(P.m) if P.cl[k]==0 and P.cu[k]==np.inf and len(nz(k))==3 and nz(k).get(t_)==1]; Z={}
for k in z2: r=nz(k); z=[j for j in r if j in P.int]; o=[j for j in r if j not in (t_,z[0])]; assert len(z)==1 and r[o[0]]==1; Z[o[0]]=(-r[z[0]],z[0])
for s in range(200):
    r=nz(3800+s); assert r=={1800+s:1.,3606+s:-100.} and P.cl[3800+s]==P.cu[3800+s]==0; A[s,0]=G[3606+s]; u=1800+s; zs=None
    for j in range(10):
        qq,z=Z[u]; assert zs in (None,z); zs=z; assert s==0 or q[j]==qq; q[j]=qq
        if j<9: y,c0,g=nxt[u]; assert c0==qq; A[s,j+1]=G[g]; u=y
    assert z==4207+s and nz(4003+s)=={3606+s:1.,4007+s:-1.}
assert P.cl[4203]==P.cl[6204]==180 and set(nz(4203))==set(range(4007,4207)) and set(nz(6204))==set(range(4207,4407)) and nz(4002)=={j:-1. for j in W} and P.cl[4002]==P.cu[4002]==-1 and all(P.lb[j]==0 for j in W)
ub=objective(P,X); print('q',q,'listed',ub,'viol',violation(P,X),'w',X[W]); open('runs/saa2.txt','w').write('180\n'+' '.join('%.17g'%v for v in q)+'\n'+'\n'.join(' '.join('%.17g'%v for v in r) for r in A.reshape(-1,5)))
run=lambda *a:subprocess.run(['./saa2','runs/saa2.txt',*map(str,a)],capture_output=True,text=True)
for t in (ub+1e-6,ub*(1-1e-4),ub-.1): print('scenarios ok at listed w, t=%.6f:'%t,run(1,'%.17g'%t,0,*['%.17g'%v for v in X[W]]).stdout.strip())
if __name__=='__main__' and len(sys.argv)>2:
    for rel in map(float,sys.argv[3].split(',')):
        o=run(sys.argv[1],'%.17g'%(ub*(1-rel)),sys.argv[2]); print('rel',rel,o.stdout.strip(),o.stderr.strip()[-60:],flush=True)
        if 'PROVED' in o.stdout: r=rec('saa_2',ub*(1-rel),'numeric-cert','each scenario condition is convex in the portfolio after discounting; branch and bound over the 4-dim simplex with tangent bounds (%s boxes): fewer than 180 scenarios can hold for t below the bound'%o.stdout.split()[4],x=list(X)); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')},flush=True)
        else: break
