# recorded: chimera_mgw-c8-507-onc8-01, chimera_mgw-c8-507-onc8-02, chimera_selby-c8-onc8-01, chimera_selby-c8-onc8-02
cd . && cat > rec_chi.py <<'EOF'
from chim import *; from ledger import rec; import re
E=[int(l.split()[1]) for l in open('runs/chidp.log') if l.startswith('EMIN')]; NM=['chimera_selby-c8-onc8-01','chimera_selby-c8-onc8-02','chimera_mgw-c8-507-onc8-01','chimera_mgw-c8-507-onc8-02']; assert len(E)==4
for nm,e in zip(NM,E):
    P,N,J,C,sg=ising(nm); D=2 if 'mgw' in nm else 20; opt=-C-Fr(e,D); X=[solx(P,d) for d in readsol(nm).values()]; b=max((x for x in X if violation(P,x)==0),key=lambda x:objective(P,x)); print(nm,'optimum',float(opt),'best listed point',objective(P,b)); assert abs(float(opt)-objective(P,b))<1e-9
    r=rec(nm,float(opt),'exact','Chimera C8 Ising ground state by exact min-plus dynamic program over all 2^32 row states (treewidth 32)',x=list(b),optimal=True); print('  ',r['listed_dual'],r['new_dual'],r['listed_primal'],r['closed'])
EOF
.venv/bin/python rec_chi.py | cut -c1-160
cat > c16.py <<'EOF'
from strip import *; from chim import ising; import sys
from nl import *
def run(nm,D,w,starts,tl,th=None,target=None,best=None,threads=5,SC=1024,lam0=1.):
    a=load('runs/%s.chi'%nm,16); S=Dec(a,w,starts,SC,th,threads); return a,S,optimise(S,target,tl,np.random.default_rng(0),best,lam0=lam0)
if __name__=='__main__':
    nm,Emin,D=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); tl=float(sys.argv[4]); P,N,J,C,sg=ising(nm); f=lambda e:float(-C-Fr(e)/D)
    a,S,(lb,th,ub,s,it)=run(nm,D,4,[0,3,6,9,12],tl,target=Emin); eb=-(-lb//S.SC); print(nm,'w=4: E>=%.3f -> int %d (parity step 2: %d) | objective bound %.3f, listed primal %.3f, my primal %.3f, its %d'%(lb/S.SC,eb,eb,f(eb),f(Emin),f(ub),it))
    np.save('runs/%s.th4.npy'%nm,np.array(th,dtype=object),allow_pickle=True); np.save('runs/%s.s.npy'%nm,s) if s is not None else 0
EOF
(.venv/bin/python c16.py chimera_mgw-c16-2031-01 -4020 2 85 2>&1 | tail -5 & .venv/bin/python c16.py chimera_selby-c16-01 -14960 20 85 2>&1 | tail -5; wait) | cut -c1-220
