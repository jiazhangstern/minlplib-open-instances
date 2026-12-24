"""parse a waternd_*.gms model: pipes (from,to,K), classes (area,cost), demands, head bounds, velocity factor"""
import re,sys,numpy as np
def load(nm):
    S=open('data/minlplib/x_gms2/%s.gms'%nm).read(); E=re.findall(r'\n(e\d+)\.\.(.*?)=(E|G|L)=\s*([-\d.eE+]+)\s*;',S,re.S); num=r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?'; bal=[];hy=[];vel={};ar={};one=[];cost={}
    for n,t,o,r in E:
        t=re.sub(r'\s+','',t); r=float(r)
        if 'objvar' in t: cost={int(b):-float(c) for c,b in re.findall(r'(%s)\*b(\d+)'%num,t)}; assert r==0
        elif 'SignPower' in t: m=re.fullmatch(r'SignPower\(x(\d+),1\.852\)-(%s)\*\((%s)\*x(\d+)\)\*\*2\.435\*\(x(\d+)-x(\d+)\)'%(num,num),t); assert m and r==0,t; hy.append((int(m[1]),float(m[2]),float(m[3]),int(m[4]),int(m[5]),int(m[6])))
        elif 'b' in t and 'x' in t: v=int(re.match(r'x(\d+)-',t)[1]); assert r==0; ar[v]=[(int(b),-float(c)) for c,b in re.findall(r'(%s)\*b(\d+)'%num,t)]
        elif 'b' in t: one.append([int(b) for b in re.findall(r'b(\d+)',t)]); assert r==1
        else:
            J=[(-1. if a=='-' else 1.,float(c) if c else 1.,int(v)) for a,c,v in re.findall(r'([-+]?)(?:(%s)\*)?x(\d+)'%r'\d*\.?\d+',t)]
            if o in 'LG': assert r==0 and len(J)==2; vel[J[0][2]]=J[1][1]
            else: bal.append(({v:a*c for a,c,v in J},r))
    lo={int(a):float(b) for a,b in re.findall(r'\bx(\d+)\.lo = (%s);'%num,S)}; up={int(a):float(b) for a,b in re.findall(r'\bx(\d+)\.up = (%s);'%num,S)}; fx={int(a):float(b) for a,b in re.findall(r'\bx(\d+)\.fx = (%s);'%num,S)}
    return dict(bal=bal,hy=hy,vel=vel,ar=ar,one=one,cost=cost,lo=lo,up=up,fx=fx,E=E)
def net(nm):
    M=load(nm); hs=sorted({h for p in M['hy'] for h in p[4:6]}); ix={h:i for i,h in enumerate(hs)}; PI=[]
    for q,K,c,a,ha,hb in M['hy']: cl=M['ar'][a]; PI.append((ix[ha],ix[hb],K*c**2.435,M['vel'][q],[x[1] for x in cl],[M['cost'][x[0]] for x in cl],[x[0] for x in cl],q,a))
    qs={p[7]:i for i,p in enumerate(PI)}; dem=np.full(len(hs),np.nan)
    for J,r in M['bal']:   # sum of signed flows = r ; find the node: all pipes with sign +1 leave the node or enter it
        c=None
        for v,s in J.items(): p=PI[qs[v]]; S={p[0] if s>0 else p[1]}; c=S if c is None else c&S; 
        c2=None
        for v,s in J.items(): p=PI[qs[v]]; S={p[1] if s>0 else p[0]}; c2=S if c2 is None else c2&S
        assert (len(c)==1)!=(len(c2)==1) or len(J)==1,(J,c,c2)
        if len(J)==1: v,s=list(J.items())[0]; p=PI[qs[v]]; cand=[(p[0] if s>0 else p[1],-r),(p[1] if s>0 else p[0],r)]
        else: cand=[(c.pop(),-r)] if len(c)==1 else [(c2.pop(),r)]
        if len(cand)==1: assert np.isnan(dem[cand[0][0]]); dem[cand[0][0]]=cand[0][1]   # outflow - inflow = -demand -> net inflow = demand
        else: PEND.append((cand,J,r))
    return M,hs,PI,dem
PEND=[]
def finish(dem,fixed):
    ch=True
    while PEND and ch:
        ch=False
        for t in list(PEND):
            c=[a for a in t[0] if np.isnan(dem[a[0]]) and a[0] not in fixed]
            if len(c)==1: dem[c[0][0]]=c[0][1]; PEND.remove(t); ch=True
    return dem
if __name__=='__main__':
    for nm in sys.argv[1:]:
        PEND.clear(); M,hs,PI,dem=net(nm); fx=[i for i,h in enumerate(hs) if h in M['fx']]; dem=finish(dem,fx); src=[i for i in range(len(hs)) if np.isnan(dem[i])]; print(nm,'nodes',len(hs),'pipes',len(PI),'fixed heads',fx,'nodes without balance',src,'pending',len(PEND),'demand sum',np.nansum(dem),'min',np.nanmin(dem),'velocity',{p[3] for p in PI},'classes',{len(p[4]) for p in PI})
        with open('runs/op/%s.net'%nm,'w') as f:
            f.write('%d %d %d\n'%(len(hs),len(PI),len(PI[0][4])))
            for i,h in enumerate(hs): fh=M['fx'].get(h); f.write('%.17g %.17g %.17g %d\n'%(0 if np.isnan(dem[i]) else dem[i],fh if fh is not None else M['lo'][h],fh if fh is not None else M['up'][h],1 if np.isnan(dem[i]) else 0))
            for p in PI: f.write('%d %d %.17g %.17g '%p[:4]+' '.join('%.17g'%a for a in p[4])+' '+' '.join('%.17g'%c for c in p[5])+'\n')
