"""model.py : reads dosemin3d.gms and compares every dose row with the coefficients used in bb.py; lists the other rows"""
import re,sys; from bb import *
S=open(R+'/data/minlplib/x_gms/dosemin3d.gms').read(); eq=re.findall(r'\n *(e\d+)\.\.(.*?)=(E|G|L)= *([-\d.eE+]+);',S,re.S); print('rows',len(eq))
num=r'[-+]?[\d.]+(?:[eE][-+]?\d+)?'; rows={}; other=[]
IDX=[494,495,496,497,499,500,504,509]; CEN={0:512,1:513,2:514,3:515,4:517,5:519}
for n,t,o,r in eq:
    t=re.sub(r'\s+','',t)
    if 'errorf' in t: rows[n]=(t,o,float(r))
    else: other.append((n,t,o,float(r)))
print('rows with errorf',len(rows),'others',len(other))
s0=rf'\((?P<q>{num})\+\((?P<a1>{num})\*errorf\(\((?P<b1>{num})\)\+(?P<k1>{num})\*sqrt\(0\.001\+(?P<r1>.*?)\)\)\)(?P<a2>{num})\*errorf\(\((?P<b2>{num})\)\+(?P<k2>{num})\*sqrt\(0\.001\+(?P<r2>.*?)\)\)\)\*(?P<w>x\d+)'
sq=rf'sqr\(\((?P<c>{num})\)\+(?:(?P<s>{num})\*)?(?P<x>x\d+)\)'
worst=0.; seen={}; n_=0
for i,(n,(t,o,r)) in enumerate(sorted(rows.items(),key=lambda z:int(z[0][1:]))):
    m=re.fullmatch(r'-\((.*)\)\+(x\d+)',t); assert m and o=='E' and r==0,(n,t[-80:]); T=list(re.finditer(s0,m[1])); rest=m[1]
    for z in T: rest=rest.replace(z[0],'#',1)
    assert re.fullmatch(r'#(\+#)*',rest),(n,rest[:200]); assert m[2]=='x%d'%(i+1)
    for z in T:
        w=int(z['w'][1:]); row=[float(z['q']),-float(z['a1']),-float(z['b1']),float(z['k1']),-float(z['a2']),-float(z['b2']),float(z['k2'])]; cs=set()
        for rr in ('r1','r2'):
            u=list(re.finditer(sq,z[rr])); assert '+'.join(x[0] for x in u)==z[rr] and len(u)==3; xs=[int(x['x'][1:]) for x in u]; assert xs[1]==xs[0]+9 and xs[2]==xs[0]+18; cs.add(xs[0])
            for x in u: row+=[-float(x['c']),float(x['s'] or 1)]
        assert len(cs)==1; c=cs.pop(); seen.setdefault((w,c),0); seen[w,c]+=1
        if w in IDX:
            s=IDX.index(w); ty,ce=SH[s]; assert CEN[ce]==c; q=Q[i,19*ty:19*ty+19]; worst=max(worst,abs(q-np.array(row)).max()); n_+=1
print('dose rows match the pattern dose_i = sum_shots D(...) w; (intensity, centre) pairs and counts:',seen); print('coefficients compared',n_,'rows x shots; largest difference to the array Q',worst)
kinds={}
for n,t,o,r in other: kinds.setdefault((re.sub(r'\d+','#',re.sub(num,'#',re.sub(r'[xb]\d+',lambda m:m[0][0]+'#',t)))[:60],o),[]).append((n,t if len(t)<200 else t[:200]+'...',r))
for k,v in kinds.items(): print(k,len(v),v[:2] if len(v)>9 else v)
t=[t for n,t,o,r in other if n=='e493'][0]; co={int(x):float((s or '+')+(c or '1').rstrip('*')) for s,c,x in re.findall(r'([+-]?)((?:[\d.]+(?:[eE][-+]?\d+)?\*)?)x(\d+)',t)}; assert all(co[i]==1 for i in range(1,492)); print('e493: sum of doses plus',{i:c for i,c in co.items() if i>491},'same as CW:',all(co.get(IDX[s])==-CW[s] for s in range(8)))
print('x493 bounds',re.findall(r'\bx493\.(?:lo|up|fx) *= *[\d.]+',S)); up={int(a):float(b) for a,b in re.findall(r'\bx(\d+)\.up *= *([-\d.eE]+)',S)}; lo={int(a):float(b) for a,b in re.findall(r'\bx(\d+)\.lo *= *([-\d.eE]+)',S)}; print('doses <= 2:',all(up[i]==2 for i in range(1,492)),'centre boxes as LO, HI:',all((lo[c+9*d],up[c+9*d])==(LO[d],HI[d]) for c in CEN.values() for d in range(3)))
print('penalties not negative:',set(range(557,1048))<=set(int(a) for a in re.findall(r'x(\d+)',re.search(r'Positive Variables(.*?);',S,re.S)[1])))
