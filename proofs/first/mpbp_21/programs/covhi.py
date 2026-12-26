"""control of a proof made by grid_hi.py: the parts cover every number of transfers, every split is a complete partition, and every settled part has a log whose RESULT line names the same case, relaxation, limits and target and says Infeasible.
python work/covhi.py STATE.json...   (several states of the same case: a value of T counts as settled when one of them settles it)"""
import sys,json,re,os
INF=999
def parts(fn):
    t=json.load(open(fn)); C={c['id']:c for c in t['cells']}; ch={}
    for c in t['cells']: ch.setdefault(c['par'],[]).append(c)
    def ok(c):
        """largest value proved for the part (None: open)"""
        if c['st']=='split':
            K=ch[c['id']]; df=[d for d in t['order'] if any(k['box'][d]!=c['box'][d] for k in K)]; assert len(df)==1,(fn,c['id'],df); d=df[0]
            assert all(k['box'][e]==c['box'][e] for k in K for e in k['box'] if e!=d); R=sorted(k['box'][d] for k in K); lo,hi=c['box'][d]; assert R[0][0]==lo and R[-1][1]==hi and all(a[1]+1==b[0] for a,b in zip(R,R[1:])),(fn,c['id'],R)
            v=[ok(k) for k in K]; return None if None in v else max(v)
        if c['st'] not in('done','sol'): return None
        L=[l for l in open(c['log']) if l.startswith('RESULT')]; assert len(L)==1,c['log']; m=re.match(r"RESULT mpbp_(\S+) (\S+) (\[.*\]) seed (\d+) cols \d+ rows \d+ (.+?) obj (\S+) bound (\S+) nodes",L[0]); o=eval(m.group(3)); assert m.group(1)==t['n'] and m.group(2)==t['spec'] and 'cut=%r'%t['cut'] in o,(L[0],t['spec'])
        bx={d:v for d,v in c['box'].items() if v!=[0,INF]}; ob={q.split(':')[0]:[int(v) for v in q.split(':')[1:]] for q in o if q.count(':')==2}; assert bx==ob,(bx,ob); assert all(q in t['opt'] or q=='v' or q.startswith('cut=') or q.count(':')==2 for q in o),o
        if c['st']=='done': assert m.group(5)=='Infeasible'; return t['cut']
        assert m.group(5)=='Optimal'; return max(t['cut'],float(m.group(7)))
    top=sorted(ch[None],key=lambda c:c['box']['T']); R=[c['box']['T'] for c in top]; assert R[0][0]==0 and R[-1][1]==INF and all(a[1]+1==b[0] for a,b in zip(R,R[1:])),R
    return t,[(c['box']['T'],ok(c)) for c in top]
if __name__=='__main__':
    B={}; 
    for fn in sys.argv[1:]:
        t,P=parts(fn); print(fn,'thresholds',t['spec'],'target',t['cut'],'options',t['opt']); print('   settled',[(p,v) for p,v in P if v is not None]); print('   open   ',[p for p,v in P if v is None])
        for (lo,hi),v in P:
            if v is not None:
                for k in ([lo] if lo==hi else ['%d..%d'%(lo,hi)]): B.setdefault(k,[]).append(v)
    print('best over the files:',{k:(min(v),len(v)) for k,v in sorted(B.items(),key=str)})
