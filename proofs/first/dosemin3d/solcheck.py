"""solcheck.py file.sol : every equation, bound and binary of dosemin3d.gms at the values of a .sol file; GAMS errorf = normal distribution function"""
import re,sys,math
S=open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)),'../../../programs/data/minlplib/x_gms/dosemin3d.gms')).read(); V={a:float(b) for a,b in (l.split() for l in open(sys.argv[1]))}
env=dict(errorf=lambda x:.5*math.erfc(-x/math.sqrt(2)),sqrt=math.sqrt,sqr=lambda x:x*x); w=0; n=0
eq=re.findall(r'\n *(e\d+)\.\.(.*?)=(E|G|L)= *([-\d.eE+]+);',S,re.S)
for a,t,o,r in eq:
    v=eval(re.sub(r'\b([xb]\d+|objvar)\b',lambda m:'(%r)'%V.get(m[1],0.),re.sub(r'\s+',' ',t).strip()),env)-float(r); n+=1; w=max(w,abs(v) if o=='E' else v if o=='L' else -v)
bd=0
for a,k,r in re.findall(r'\b([xb]\d+)\.(lo|up|fx) *= *([-\d.eE+]+)',S): v=V.get(a,0.)-float(r); bd=max(bd,abs(v) if k=='fx' else -v if k=='lo' else v)
print('equations',n,'largest violation %.2e'%w,'bounds %.2e'%bd,'negative x:',[k for k,v in V.items() if k!='objvar' and v<0],'binaries 0/1:',all(v in (0,1) for k,v in V.items() if k[0]=='b'),'objvar',V['objvar'])
