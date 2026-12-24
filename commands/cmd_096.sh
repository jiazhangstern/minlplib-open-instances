# recorded: qspp_0_13_0_1_10_1, qspp_0_14_0_1_10_1, qspp_0_15_0_1_10_1
cd . && cat > qspp.c <<'EOF'
// enumerate every source-sink path of an acyclic digraph with exact integer quadratic cost.  Input: nv ns; arcs tail head lin; then symmetric pair costs
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
static int nn,na,S,Tn,*t,*h; static long *Q; static long *lin; static long best=LONG_MAX,np; static int out[4096][8],od[4096]; static int path[4096],bp[4096],bl; static long *acc[256];
// acc[d][a] = lin[a] + sum of pair costs between a and the arcs chosen so far
static int B; static void rec(int v,int d,long c){ if(B&&c>=best) return; if(v==Tn){ np++; if(c<best){best=c;bl=d;memcpy(bp,path,sizeof(int)*d);} return; }
  for(int i=0;i<od[v];i++){ int a=out[v][i]; long c2=c+acc[d][a]; if(B&&c2>=best) continue; const long*q=Q+(long)a*na; long*x=acc[d],*y=acc[d+1]; for(int j=0;j<na;j++) y[j]=x[j]+q[j]; path[d]=a; rec(h[a],d+1,c2); } }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); B=atoi(av[2]); if(fscanf(f,"%d%d%d%d",&nn,&na,&S,&Tn)!=4) return 1; t=malloc(4*na);h=malloc(4*na);lin=malloc(8*na);Q=calloc((long)na*na,8); for(int i=0;i<na;i++){ if(fscanf(f,"%d%d%ld",t+i,h+i,lin+i)!=3) return 1; out[t[i]][od[t[i]]++]=i; } int a,b; long w; while(fscanf(f,"%d%d%ld",&a,&b,&w)==3){ Q[(long)a*na+b]+=w; Q[(long)b*na+a]+=w; }
  for(int d=0;d<256;d++) acc[d]=malloc(8*na); memcpy(acc[0],lin,8*na); rec(S,0,0); printf("min %ld paths %ld len %d :",best,np,bl); for(int i=0;i<bl;i++) printf(" %d",bp[i]); puts(""); return 0; }
EOF
clang -O3 -mcpu=native -o qspp qspp.c && cat > qspp.py <<'EOF'
import sys,subprocess,networkx as nx,itertools; from nl import *; from ledger import rec,table; from show import full_poly; from math import comb
T=table().set_index('name')
for nm in sys.argv[1:]:
    P=read(nm); q=full_poly(P); assert P.sense=='min' and set(P.int)==set(range(P.n)) and all(l==0 and u==1 for l,u in zip(P.lb,P.ub)) and all(not P.con[k] or P.con[k]==('n','0') for k in range(P.m)) and all(P.cl[k]==P.cu[k] for k in range(P.m))
    D=1
    while any(abs(v*D-round(v*D))>1e-9 for v in q.values()): D*=10
    ends={j:{} for j in range(P.n)}; sg=[1]*P.m; rows=[{j:c for j,c in P.J[k].items() if c} for k in range(P.m)]
    for k,r in enumerate(rows):
        for j,c in r.items(): assert abs(c)==1; ends[j][k]=c
    assert all(len(e)<=2 for e in ends.values())
    # orient rows so that each arc has +1 (leaves) in its tail row and -1 (enters) in its head row
    G=nx.Graph([(*e,dict(s=1 if len(set(e.values()))==2 else -1)) for e in ends.values() if len(e)==2]); s0=[k for k in range(P.m) if P.cl[k]>0][0]
    for a,b in nx.bfs_edges(G,s0): sg[b]=sg[a]*G[a][b]['s']
    sup=[P.cl[k]*sg[k] for k in range(P.m)]; arcs=[]
    for j in range(P.n):
        tl=[k for k,c in ends[j].items() if c*sg[k]>0]; hd=[k for k,c in ends[j].items() if c*sg[k]<0]; assert len(tl)<=1 and len(hd)<=1; arcs.append((tl[0] if tl else P.m,hd[0] if hd else P.m))
    src=[k for k in range(P.m) if sup[k]==1]; snk=[k for k in range(P.m) if sup[k]==-1]; assert len(src)==1 and len(snk)<=1 and all(v in(-1,0,1) for v in sup); snk=snk[0] if snk else P.m
    DG=nx.MultiDiGraph(arcs); assert nx.is_directed_acyclic_graph(DG) and DG.out_degree(snk)==0 and DG.in_degree(src[0])==0     # acyclic: every binary solution is exactly one source-sink path
    cnt={v:0 for v in DG}; cnt[src[0]]=1
    for v in nx.topological_sort(DG):
        for _,w in DG.out_edges(v): cnt[w]+=cnt[v]
    c0=q.get((),0); f='runs/%s.qs'%nm
    with open(f,'w') as o:
        o.write('%d %d %d %d\n'%(P.m+1,P.n,src[0],snk)+''.join('%d %d %d\n'%(a,b,round(D*(q.get((j,),0)+q.get((j,j),0)))) for j,(a,b) in enumerate(arcs))+''.join('%d %d %d\n'%(*k,round(D*v)) for k,v in q.items() if len(k)==2 and k[0]!=k[1]))
    neg=min(q.values())<0; out=subprocess.run(['./qspp',f,'0' if cnt[snk]<2e7 else ('0' if neg else '1')],capture_output=True,text=True).stdout.split(); v=int(out[1])/D+c0; x=np.zeros(P.n); x[[int(a) for a in out[out.index(':')+1:]]]=1
    print(nm,'nodes',P.m,'arcs',P.n,'paths',cnt[snk],'enumerated',out[3],'min',v,'model value',objective(P,x),violation(P,x),'listed',T.primalbound[nm],T.dualbound[nm],flush=True); assert abs(v-objective(P,x))<1e-6 and violation(P,x)<1e-9
    r=rec(nm,v,'exact','quadratic shortest path on an acyclic grid: complete enumeration of all %d source-sink paths, integer costs'%cnt[snk],x=list(x),optimal=True); print('   closed',r['closed'],r['listed_dual'],r['new_dual'],r['listed_primal'])
EOF
.venv/bin/python -c "
from common import table
T=table(); print([n for n in T.name if 'qspp' in n])"
perl -e 'alarm 110; exec @ARGV' .venv/bin/python qspp.py qspp_0_13_0_1_10_1 qspp_0_14_0_1_10_1 qspp_0_15_0_1_10_1 2>&1 | cut -c1-300
