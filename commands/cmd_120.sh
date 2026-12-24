# recorded: mbtd
cd . && cat > mbtd.c <<'EOF'
// min over cyclic item sequences (item 0 at position 0, all 9! others) and slot orders s with cyclic travel exactly 18 of sum_j max(b_j, 25000*|s_j-s_{j+1}|); units 1e-5
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int S[10][10],off; static long best=1L<<60,cnt; static int bq[10],bs[10]; static int (*D)[10],(*Sl)[10]; static int nd;
static void gen(int*s,int k,int used,int tr){ if(tr>18) return; if(k==10){ if(tr+abs(s[9]-s[0])==18){ memcpy(Sl[nd],s,40); for(int j=0;j<10;j++) D[nd][j]=25000*abs(s[j]-s[(j+1)%10]); nd++; } return; } for(int v=0;v<10;v++) if(!(used>>v&1)){ s[k]=v; gen(s,k+1,used|1<<v,k?tr+abs(v-s[k-1]):0); } }
int main(int ac,char**av){ FILE*f=fopen(av[1],"r"); if(fscanf(f,"%d",&off)!=1) return 1; for(int i=0;i<100;i++) if(fscanf(f,"%d",&S[i/10][i%10])!=1) return 1; D=malloc(400*40000);Sl=malloc(400*40000); int s[10]; gen(s,0,0,0); printf("slot orders with travel 18: %d\n",nd);
  int p[10]; for(int i=0;i<10;i++)p[i]=i; // permutations of p[1..9] by Heap's algorithm
  int c[10]={0}; int i=1; for(;;){ cnt++; int b[10]; long sb=0; // setup of pair (pos k-1,k) shares time with feeder pair (k-1+off,k+off)
    for(int k=0;k<10;k++){ int u=S[p[(k+9)%10]][p[k]]; if(u<25000)u=25000; b[(k+9+off)%10]=u; sb+=u; }
    if(sb<best) for(int d=0;d<nd;d++){ long t=0; for(int j=0;j<10;j++) t+=b[j]>D[d][j]?b[j]:D[d][j]; if(t<best){best=t;memcpy(bq,p,40);memcpy(bs,Sl[d],40);} }
    while(i<9&&c[i]>=i) c[i++]=0; if(i>=9) break; int a=i%2?c[i]:0; int t=p[1+a];p[1+a]=p[1+i];p[1+i]=t; c[i]++; i=1; }
  printf("sequences %ld min %ld seq",cnt,best); for(int j=0;j<10;j++)printf(" %d",bq[j]); printf(" slots"); for(int j=0;j<10;j++)printf(" %d",bs[j]); puts(""); return 0; }
EOF
clang -O3 -mcpu=native -o mbtd_c mbtd.c && .venv/bin/python - <<'EOF'
import json,subprocess,numpy as np; d=json.load(open('runs/mbtd.json')); S=np.array(d['S']); I=np.round(S*1e5).astype(int); assert abs(I/1e5-S).max()<1e-12 and (I==I.T).all()
open('runs/mbtd.txt','w').write('%d\n'%d['off']+' '.join(map(str,I.flatten()))); o=subprocess.run(['./mbtd_c','runs/mbtd.txt'],capture_output=True,text=True).stdout; print(o)
from nl import *; from ledger import rec; P=read('mbtd'); w=o.split(); v=int(w[w.index('min')+1])/1e5; q=list(map(int,w[w.index('seq')+1:w.index('seq')+11])); s=list(map(int,w[w.index('slots')+1:]))
x=np.zeros(P.n); c=d['c']
for p in range(10): x[100+10*p+q[p]]=1; x[10*s[p]+c[q[p]]]=1
for k in range(10):
    a,b=d['pos'][k];a2,b2=d['pos2'][k]; x[200+k]=max(.25,S[q[a],q[b]],.25*abs(s[a2]-s[b2]))
print('value',v,'model',objective(P,x),violation(P,x)); assert v<5 and abs(v-objective(P,x))<1e-9
r=rec('mbtd',v,'exact','complete search: all 9! cyclic sequences x all slot orders with travel 18 (travel>=20 already costs 5.0), integer arithmetic',x=list(x),optimal=True); print({k:r[k] for k in('listed_dual','new_dual','listed_primal','new_primal','viol','closed')})
EOF
for f in runs/oa_*.log; do echo "$f: $(tail -1 $f | cut -c1-180)"; done
