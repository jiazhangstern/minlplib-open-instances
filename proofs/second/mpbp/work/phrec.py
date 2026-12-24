"""records for instances solved with the reduced model (ph.py).  python phrec.py NN 'glob1' 'glob2' ... ; each glob = logs of one complete pass; bound of a pass = worst cell; all early-transfer counts must be covered"""
import sys,re,glob; sys.path[:0]=['work','.']
from record import *
def pas(n,g,best):
    C=[]
    for f in [f for g_ in g.split(',') for f in glob.glob(g_)]:
        for l in open(f):
            m=re.match(r"RESULT mpbp_%s (\w+) bound (\S+) best known (\S+) .*?(\[.*\])"%n,l)
            if not m: continue
            o=m.group(4); t=re.search(r"T1:(\d+):(\d+)",o); s=re.search(r"'S:(\d+):(\d+)",o); lo,hi=(int(t.group(1)),int(t.group(2))) if t else (0,9999); sl,sh=(int(s.group(1)),int(s.group(2))) if s else (0,9999); st=m.group(1); bk=float(m.group(3)); ub=float(m.group(2))
            C.append((lo,hi,sl,sh,bk-5e-5*abs(bk)+0. if st=='infeasible' else ub,'tail' in o))
    B={}
    for T in list(range(0,130))+[9999]:
        L=[min([c[4] for c in C if c[0]<=T<=c[1] and c[2]<=S<=c[3]],default=1e99) for S in (range(0,T+1) if T<9999 else [9999])]; B[T]=max(L)
    return max(max(B.values()),best),B,len(C)
if __name__=='__main__':
    n=sys.argv[1]; nm='mpbp_'+n; best=float(open('work/sol/'+nm+'.sol').readline().split()[1]); R=[pas(n,g,best) for g in sys.argv[2:]]
    for b,B,k in R: print('pass: cells',k,'bound',b,{t:round(v,2) for t,v in B.items() if best+1e-9<v<1e98},'uncovered',[t for t,v in B.items() if v>1e98][:20])
    if '-dry' in os.environ.get('PHREC',''): sys.exit()
    fin=[b for b,_,_ in R if b<1e98]; r=json.load(open('results/%s.json'%nm)); d=min(fin)
    if d<=r['new_dual'] or r['new_dual'] is None:
        how='mixed-integer reformulation by source commodities, with the periods after the last supply replaced by an equivalent end stage: from then on no tank changes its composition, so only which tank serves which later period matters. Split by the number of transfers up to the last supply; each part solved separately by SCIP 10, bound = largest over all parts (all counts covered)'
        chk='reduced model compared with the full one on random restrictions (equal optimal values whenever both finished); every point re-evaluated on the original model; '+('%d complete passes with different random seeds, bounds %s; '%(len(fin),', '.join('%.4f'%b for b in sorted(fin))) if len(fin)>1 else 'one seed per part so far; ')+'SCIP tolerance 1e-6'
        rec(nm,d,'solver',how,chk)
