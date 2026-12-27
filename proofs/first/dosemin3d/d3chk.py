"""independent evaluation of dosemin3d from the raw .gms text (every equation and bound), high precision"""
import re,sys,numpy as np,math; import mpmath as mp; mp.mp.dps=30
S=open('data/minlplib/x_gms/dosemin3d.gms').read(); z=np.load(sys.argv[1]); C,w,off=z['C'],z['w'],int(z['off'])
IDX=[494,495,496,497,499,500,504,509]; LOC=[0,0,1,1,2,3,4,5]; cen={0:512,1:513,2:514,3:515,4:517,5:519}; print('centres',C.round(4).tolist(),'weights',w.round(5).tolist(),'off',off)
X={i:0. for i in range(1,1048)}
for k,c in cen.items(): X[c],X[c+9],X[c+18]=map(float,C[k])
for i,j in enumerate(IDX): X[j]=float(w[i])
fixed={int(a):float(b) for a,b in re.findall(r'\bx(\d+)\.fx *= *([-\d.eE]+)',S)}; lo={int(a):float(b) for a,b in re.findall(r'\bx(\d+)\.lo *= *([-\d.eE]+)',S)}; up={int(a):float(b) for a,b in re.findall(r'\bx(\d+)\.up *= *([-\d.eE]+)',S)}
free=re.search(r'Positive Variables(.*?);',S,re.S); posv=set(int(a) for a in re.findall(r'x(\d+)',free.group(1))) if free else set()
b={539+j:0. for j in range(18)}
for j in IDX: b[539+j-494]=1. if X[j]>0 else 0.
X[493]=sum(b.values())
eq=re.findall(r'\n(e\d+)\.\.(.*?)=(E|G|L)= *([-\d.eE+]+);',S,re.S); print('equations read',len(eq))
def errorf(x): return .5*math.erfc(-x/math.sqrt(2))      # GAMS errorf is the standard normal distribution function
def make(F):
    return {'errorf':F,'sqrt':math.sqrt,'sqr':lambda x:x*x}
for nm,F in (('GAMS errorf = normal cdf',errorf),('erf',math.erf)):
    env=make(F); Y=dict(X)
    E=lambda t:eval(re.sub(r'\bx(\d+)\b',r'X[\1]',re.sub(r'\bb(\d+)\b',r'b[\1]',re.sub(r'\s+',' ',t).strip())),dict(env,X=Y,b=b))
    ex=[(n,re.sub(r'\s+',' ',t).strip(),o,float(r)) for n,t,o,r in eq]
    for n,t,o,r in ex:
        k=int(n[1:])
        if 495<=k<=985: Y[k-494]=0.; Y[k-494]=-E(t)
    for n,t,o,r in ex:
        k=int(n[1:])
        if 2<=k<=493 and o=='G' and len(re.findall(r'x\d+',t))==2: a,c=[int(q) for q in re.findall(r'x(\d+)',t)]; Y[c]=max(0.,r-Y[a])
    vi={}
    for n,t,o,r in ex:
        if n=='e1': continue
        v=E(t)-r; vi[n]=abs(v) if o=='E' else max(0,v) if o=='L' else max(0,-v)
    bd=max([abs(Y[i]-v) for i,v in fixed.items() if i in Y]+[l-Y[i] for i,l in lo.items()]+[Y[i]-u for i,u in up.items()]+[-Y[i] for i in posv]); wv=max(vi,key=vi.get)
    obj=sum(Y[i] for i in range(557,1048)); print(nm,': objective',obj,'largest row violation',vi[wv],wv,'largest bound violation',bd,'dose range',min(Y[i] for i in range(1,492)),max(Y[i] for i in range(1,492)))
