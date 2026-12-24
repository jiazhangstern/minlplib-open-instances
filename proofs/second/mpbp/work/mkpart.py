"""partition files from the RESULT lines of one complete pass"""
import glob,re,json,ast
SRC={'09':'runs/[yz]09*.log runs/e09*.log','22':'runs/z22_*.log runs/e22*.log','48':'runs/z48_*.log runs/e48*.log','03':'runs/G03_*.log','47':'runs/p47v_*.log','35':'runs/k35_*_s2.log runs/k35_36_36_s3.log'}
for n,g in SRC.items():
    P=[]
    for f in sorted({f for q in g.split() for f in glob.glob(q)}):
        for l in open(f):
            m=re.match(r'RESULT mpbp_%s (\w+) bound (\S+) best known (\S+) .*? nodes (\d+) .*? (\d+)s .*?(\[.*\])'%n,l)
            if m: o=[a for a in ast.literal_eval(m.group(6))]; best=float(open('work/sol/mpbp_%s.sol'%n).readline().split()[1]); P.append((f,m.group(1),float(m.group(2)),int(m.group(4)),int(m.group(5)),o,best))
    # a part that hit its limit and was replaced by finer ones is dropped if the finer ones cover it; checked afterwards with cov.py
    keep=[p for p in P if not (p[1]=='timelimit' and p[2]>p[6]*(1+1e-5) and n in('09','03'))]
    json.dump(dict(instance='mpbp_'+n,script='ph.py' if n=='35' else 'mpc.py',first_seed=2001,note='every part is a box of counts: T all transfers, S fillings from supplies, D deliveries; S_s_t = fillings from supply s in period t; T1 = transfers up to the last supply period',parts=[dict(options=p[5],time_limit=7200 if n not in('35',) else 3600,earlier_status=p[1],earlier_nodes=p[3],earlier_seconds=p[4],earlier_log=p[0]) for p in keep]),open('partitions/mpbp_%s.json'%n,'w'),indent=1); print(n,len(P),'->',len(keep),sum(p[4] for p in keep),'s')
