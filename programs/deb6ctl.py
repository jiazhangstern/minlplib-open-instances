"""control: the listed deb6 point must satisfy every linear row that replaces a square root, in every copy; also print how sharp each is"""
from cap1 import *; import cap1
P,X,UB=full('deb6')
for c in range(6):
    s=make('deb6',c); Y=X[s.P.keep]; zs={z for z,*_ in s.soc}; w=[]
    for r,h in zip(s.G,s.Gb):
        if len(r)==2 and set(r)&zs and all(k in s.y or k<len(s.y) for k in r):
            try: w.append(sum(v*Y[s.y[k]] for k,v in r.items())-h)
            except Exception as e: w.append(('err',str(e)))
    print('copy',c,'soc rows',len(s.soc),'linear',s.nlin,'sharpened',getattr(s,'nsharp',0),'two-term rows on apparent power',len(w),'worst (must be <=0) %.3e'%max(w),'tightest slack %.3e'%-max(w))
