"""control: which part of the partition holds the best point (after the earlier-transfer rule), and what did the runs say about it?  python ptpart.py NN dir1 dir2 ...
An answer 'infeasible' for that part would be a false one: the cutoff lies below the value of the point."""
import sys,json,re,io,contextlib,subprocess,os
n=sys.argv[1]; D=json.load(open('partitions/mpbp_%s.json'%n)); B=[dict((q.split(':')[0],tuple(map(int,q.split(':')[1:]))) for o in c['options'] if o.startswith('fix=') for q in o[4:].split(',')) for c in D['parts']]; dims=sorted({d for b in B for d in b})
t=subprocess.run([sys.executable,'work/canon.py',n]+dims,capture_output=True,text=True).stdout; print(t.split('moved')[1].split('\n')[0][:200]); a=eval(re.search(r'^after (.*)$',t,re.M)[1]); print(re.search(r'^shifted schedule.*$',t,re.M)[0])
def show(w,c):
    I=[i for i,b in enumerate(B) if all(l<=c[d]<=h for d,(l,h) in b.items())]; print(w,'lies in the parts',I)
    for i in I:
        for d in sys.argv[2:]:
            f='%s/part_%02d.log'%(d,i); r=re.search(r'^RESULT .*?nodes \d+',open(f).read(),re.M) if os.path.exists(f) else None; print('   ',f,r[0] if r else 'no result yet')
    return I
I=show('shifted point',a); assert len(I)==1
