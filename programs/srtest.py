import random,itertools,subprocess                       # brute-force test on random small cases, odd and even n
random.seed(1); bad=0
for n in (5,6,7,8,7,8,6,5):
    l=[random.randint(1,9) for _ in range(n)]; c=[[0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i): c[i][j]=c[j][i]=random.randint(0,6)
    open('runs/t.dat','w').write('%d\n%s\n'%(n,' '.join(map(str,l)))+'\n'.join(' '.join(map(str,r)) for r in c)+'\n')
    b=min(sum(c[p[a]][p[b]]*sum(l[p[t]] for t in range(a+1,b)) for a in range(n) for b in range(a+1,n)) for p in itertools.permutations(range(n)))
    o=int(subprocess.run(['./srdp16','runs/t.dat','2'],capture_output=True,text=True).stdout.split('OPT ')[1].split()[0]); bad+=o!=b
print('DP vs brute force mismatches',bad)
