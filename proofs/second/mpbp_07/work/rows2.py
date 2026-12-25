"""reads the logs of the two widened runs of a stored partition part by part: same box and options as in the partition file, right seed, widening on, final result, no time limit.
python rows2.py NN dirA seedA dirB seedB     exit code 1 if anything is missing or different"""
import sys,json,re,os,ast
n=sys.argv[1]; D=json.load(open('partitions/mpbp_%s.json'%n)); bad=[]; bk=float(open('work/sol/mpbp_%s.sol'%n).readline().split()[1])
for d,s0 in zip(sys.argv[2::2],map(int,sys.argv[3::2])):
    S={}; w=-1e99; h=0; sv=set()
    for i,c in enumerate(D['parts']):
        f='%s/part_%02d.log'%(d,i); t=open(f).read() if os.path.exists(f) else ''; r=re.search(r"^RESULT (\S+) (\w+) bound (\S+) best known (\S+) .*? (\d+)s (\[.*?\])",t,re.M); q=re.search(r'^RUN random seed shift (\d+), time limit',t,re.M); v=re.search(r'^RUN python.*$',t,re.M)
        if not r or not q: bad.append((f,'no final result')); continue
        o=ast.literal_eval(r[6]); st=r[2]; b=float(r[3]); S[st]=S.get(st,0)+1; h+=int(r[5]); sv.add(v[0][4:] if v else '?')
        if r[1]!=D['instance'] or set(o)-{'v'}!=set(c['options'])|{'th=0.001','dl=4.5e-05' if 'dl=4.5e-05' in o else 'dl=4.5e-5'} or int(q[1])!=s0+i or abs(float(r[4])-bk)>1e-3: bad.append((f,'options, seed or best value differ'))
        if st not in('infeasible','duallimit','optimal'): bad.append((f,st))
        if st!='infeasible': w=max(w,b)
    print(d,'seeds',s0,'+ part number |',S,'| largest bound %.4f'%w,'| solver time %.1f h'%(h/3600),'|',sorted(sv))
print('parts',len(D['parts']),'problems',len(bad),bad[:5]); sys.exit(bool(bad))
