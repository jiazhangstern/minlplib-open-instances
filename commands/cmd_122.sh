# recorded: maxcsp-ehi-85-297-12, maxcsp-ehi-85-297-36, maxcsp-ehi-85-297-71, maxcsp-ehi-90-315-70
cd . && cat > dpll.c <<'EOF'
// complete DPLL (unit propagation, most-constrained branching) with no learning; prints SAT + model or UNSAT + node count
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int nv,nc,cl[20000][3],len[20000],oc[2][512][4000],no[2][512],val[512],tr[512],tn; static long nodes; static int nt[20000],nf[20000];
static int set(int v,int b){ val[v]=b; tr[tn++]=v; int bad=0; for(int i=0;i<no[b][v];i++) nt[oc[b][v][i]]++; for(int i=0;i<no[1-b][v];i++){ int c=oc[1-b][v][i]; nf[c]++; if(!nt[c]&&nf[c]==len[c]) bad=1; } return !bad; }
static void undo(int to){ while(tn>to){ int v=tr[--tn],b=val[v]; for(int i=0;i<no[b][v];i++) nt[oc[b][v][i]]--; for(int i=0;i<no[1-b][v];i++) nf[oc[1-b][v][i]]--; val[v]=-1; } }
static int prop(void){ for(int ch=1;ch;){ ch=0; for(int c=0;c<nc;c++) if(!nt[c]&&nf[c]==len[c]-1){ for(int i=0;i<len[c];i++){ int l=cl[c][i],v=l>>1; if(val[v]<0){ if(!set(v,l&1)) return 0; ch=1; break; } } } } return 1; }
static int rec(void){ nodes++; int m=tn; if(!prop()) return 0; double s[512]; int bv=-1; memset(s,0,sizeof s); for(int c=0;c<nc;c++) if(!nt[c]) for(int i=0;i<len[c];i++){int v=cl[c][i]>>1; if(val[v]<0) s[v]+=len[c]-nf[c]==2?8:1;} for(int v=0;v<nv;v++) if(val[v]<0&&(bv<0||s[v]>s[bv])) bv=v; if(bv<0) return 1; (void)m;
  for(int b=0;b<2;b++){ int t=tn; if(set(bv,b)&&rec()) return 1; undo(t); } return 0; }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); if(fscanf(f,"%d%d",&nv,&nc)!=2) return 1; for(int c=0;c<nc;c++){ if(fscanf(f,"%d",len+c)!=1) return 1; for(int i=0;i<len[c];i++){ if(fscanf(f,"%d",&cl[c][i])!=1) return 1; int l=cl[c][i]; oc[l&1][l>>1][no[l&1][l>>1]++]=c; } } for(int v=0;v<nv;v++) val[v]=-1; int r=rec(); printf("%s nodes %ld",r?"SAT":"UNSAT",nodes); if(r) for(int v=0;v<nv;v++) printf(" %d",val[v]); puts(""); return 0; }
EOF
clang -O3 -mcpu=native -o dpll dpll.c && cat > ehi2.py <<'EOF'
from ehi import *; import subprocess,random; from ledger import rec
def dp(nv,cls,f='runs/t.cnf'): open(f,'w').write('%d %d\n'%(nv,len(cls))+'\n'.join(' '.join(map(str,[len(c)]+list(c))) for c in cls)); return subprocess.run(['./dpll',f],capture_output=True,text=True).stdout.split()
rng=random.Random(1); bad=0                    # DPLL vs brute force on small random formulas near the threshold
for t in range(150):
    n=rng.randint(5,11); C=[[2*v+rng.randint(0,1) for v in rng.sample(range(n),3)] for _ in range(int(4.3*n))]; o=dp(n,C); s=any(all(any((x>>(l>>1)&1)==(l&1) for l in c) for c in C) for x in range(1<<n)); bad+=(o[0]=='SAT')!=s
    if o[0]=='SAT': m=list(map(int,o[3:])); bad+=not all(any(m[l>>1]==(l&1) for l in c) for c in C)
print('DPLL vs brute force mismatches',bad,'of 150'); assert bad==0
for nm in sys.argv[1:]:
    P,G,C=load(nm); par,find,multi,one=recover(G,C); cl=defaultdict(dict)
    for k in par: r,s=find(k); cl[r][k]=s
    V=list(cl); side=[{} for _ in G]             # side[g][v][value] in {0,1}
    for v,r in enumerate(V):
        for k,s in cl[r].items(): g=k[0]; assert v not in side[g]; side[g][v]=[(0 if a in k[1] else 1)^s for a in range(len(G[g]))]
    assert all(len(s)==3 for s in side)
    # (1) every pair of groups that share v conflicts whenever the sides on v differ
    mem=[[g for g in range(len(G)) if v in side[g]] for v in range(len(V))]; chk=0
    for v,M in enumerate(mem):
        for g,h in itertools.combinations(M,2):
            S=C[g,h]
            for i,a in enumerate(side[g][v]):
                for j,b in enumerate(side[h][v]): chk+=1; assert a==b or (i,j) in S
    kmin=min(map(len,mem))
    # (2) formula: each group allows only the side-triples of its values
    cls=[]
    for g in range(len(G)):
        vs=sorted(side[g]); ok={tuple(side[g][v][a] for v in vs) for a in range(len(G[g]))}
        for t in itertools.product((0,1),repeat=3):
            if t not in ok: cls.append([2*v+(1-b) for v,b in zip(vs,t)])
    o=dp(len(V),cls,'runs/%s.cnf'%nm); print(nm,'variables',len(V),'clauses',len(cls),'split-implies-conflict checks',chk,'min occurrences',kmin,'formula',o[:3],flush=True)
    if o[0]=='UNSAT':
        lb=kmin-1; x=min([solx(P,d) for d in readsol(nm).values()],key=lambda x:objective(P,x)); assert violation(P,x)==0 and lb<=objective(P,x)
        r=rec(nm,float(lb),'exact','hidden 3-SAT structure: formula is unsatisfiable (complete DPLL, %s nodes), so some Boolean variable is split over its >=%d groups, giving >= %d conflicting pairs'%(o[2],kmin,lb),x=list(x),optimal=lb==objective(P,x)); print('  ',{k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','closed')})
EOF
perl -e 'alarm 110; exec @ARGV' .venv/bin/python ehi2.py maxcsp-ehi-85-297-36 maxcsp-ehi-85-297-12 maxcsp-ehi-85-297-71 maxcsp-ehi-90-315-70 2>&1 | cut -c1-300
