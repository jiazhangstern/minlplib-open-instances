import sys; sys.path.insert(0,'..'); sys.path.insert(0,'.')
src=open('./autocorr_id.py').read().split("import sys as _s")[0]; exec(src)
from fractions import Fraction as Fr
def load(n):
    P=read(n); j=next(iter(P.g)); assert P.g=={j:1.0} and P.sense=='min' and P.m==1
    p=full_poly(P,0); c=p.pop((j,)); q={k:-v/c for k,v in p.items()}
    lo,hi=P.cl[0],P.cu[0]; r=lo if lo>-1e300 else hi
    q[()]=q.get((),0)+r/c
    # objective var free & must satisfy objvar >= poly (or equality)
    ok = (lo==hi) or (c>0 and hi>1e300) or (c<0 and lo<-1e300)
    assert ok,(lo,hi,c)
    return P,q
if __name__=='__main__':
    for n in sys.argv[1:]:
        P,q=load(n); s=spin(q); idx=sorted({i for k in s for i in k}); assert idx==P.int and len(idx)==len(P.int)
        mp={v:i for i,v in enumerate(idx)}
        assert all(v.denominator==1 for v in s.values()), 'nonint'
        assert all(len(k)%2==0 for k in s)
        w=max(mp[k[-1]]-mp[k[0]] for k in s if k)
        with open(f'./autocorr/{n}.txt','w') as f:
            f.write(f'{len(idx)} {w} {len(s)}\n')
            for k,v in s.items(): f.write(' '.join(map(str,[int(v),len(k)]+[mp[i] for i in k]))+'\n')
        print(n,'N',len(idx),'w',w,'const',s.get((),0),flush=True)
