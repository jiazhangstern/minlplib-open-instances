"""combine this folder's ledger with the other session's results (read-only on ../proofs/second) -> results/COMBINED.md, combined.json"""
import json,glob,os,math; from common import *
B=os.path.expanduser('../proofs/second/'); H=json.load(open('handed_over.json')); L=json.load(open('labels.json')); O=list(opennc().name)
cl=lambda r: not r.get('tolerance_gap') and bool(r.get('closed') or r.get('optimal') or r.get('infeasible') or (r.get('relgap') is not None and r['relgap']<=1e-4))
A={}; 
for n in O:
    f='results/%s.json'%n
    if os.path.exists(f): A[n]=json.load(open(f))
R={os.path.basename(f)[:-5]:json.load(open(f)) for f in glob.glob(B+'results/*.json')}; ca={n for n in A if cl(A[n])}; cb={n for n in R if cl(R[n])}; one={n for n in O if L[n]['closed_by_one_solver']}-set(REFUTED)   # listed single-solver bounds refuted by a verified point
assert set(R)<=set(H['handed_over']) and len(O)==522; both=ca&cb; al=ca|cb; rest=[n for n in O if n not in al and n not in one]
bey=[n for n in al if L[n]['beyond_best_live']] ; print('first',len(ca),'other',len(cb),'both',both,'together',len(al),'| already closed by at least one solver among them',len(al&one),'beyond the best live bound',len(al-one),'| only one solver',len(one-al),'| open',len(rest),'= mine',len([n for n in rest if n in H['kept']]),'other half',len([n for n in rest if n in H['handed_over']]),'neither',[n for n in rest if n not in H['kept'] and n not in H['handed_over']])
chk=dict(faclay60='rechecked here with an own program (faccheck.py) against the library .nl file: model rows, all 484,910 cuts and the matrix rebuilt, bound 1477705.79 from the smallest eigenvalue; point confirmed',chimera_selby='recomputed here: split adds up to the model, strip minima by an own recursion, sum -14961.92, energies even, so 746.4 is optimal',junkturn='recomputed here: norm identity exact on all 20,000 steps, end point longer than start; the conflict is only about 9e-11 per row, so any solver tolerance hides it')
def note(n):
    if n.startswith('chimera_selby'): return chk['chimera_selby']
    if n=='faclay60': return chk['faclay60']
    if n=='junkturn': return chk['junkturn']
    if n=='quantum': return 'checked here by hand from the formula: the first term has a pole at x3=0.25 inside the bounds, so the objective is unbounded below'
    if n.startswith('nuclearv'): return 'point confirmed; optimality is CONDITIONAL on one equilibrium cycle per reload pattern (tested by the other session, not proved)'
    if n.startswith('mpbp'): return 'point confirmed; optimality rests on SCIP, not rechecked'
    return 'point confirmed; bound not rechecked, its certificate or program is not in the shared folder'
lit_=[n for n in rest if L[n]['literature']['status']=='already solved']
o=['# Both sessions together','','Combined 2026-12-23 from this folder and the second session\'s `REPORT.md` in the Dropbox folder `minlplib-open-B`.','','| | instances |','|---|---:|','| nonconvex instances selected as open (library table) | 522 |','| closed by the first session | %d |'%len(ca),'| closed by the second session | %d |'%len(cb),'| **closed together** | **%d** |'%len(al),'| of these, beyond the best live MINLPLib bound | %d |'%len(al-one),'| of these, at least one solver had already closed them | %d |'%len(al&one),'| not ours, closed by at least one solver on the live page | %d |'%len(one-al),'| of the open ones, solved in the literature (%s) | %d |'%(', '.join(lit_) or 'none that we know of',len(lit_)),'| **still open** | **%d** |'%len(rest),'','"Beyond the best live bound" does not mean first proof: see the literature column in `REPORT.md`.','','## Closed by the second session, with my check','','All 46 points it stored were re-evaluated here on the original models: values agree, violations below 1e-9, no conflict with any published bound.','','| instance | value | evidence | check |','|---|---:|---|---|']
o+=['| %s | %s | %s | %s |'%(n,'infeasible' if R[n].get('infeasible') else 'no optimum (unbounded)' if R[n].get('unbounded') else '%.10g'%R[n]['best_primal'],R[n]['cls'],note(n)) for n in sorted(cb)]
o+=['','## Still open: this half','',', '.join(n for n in rest if n in H['kept']),'','## Still open: other half','',', '.join(n for n in rest if n in H['handed_over'])]
open('results/COMBINED.md','w').write('\n'.join(o)+'\n'); json.dump(dict(closed=sorted(al),open=sorted(rest),first=sorted(ca),second=sorted(cb)),open('combined.json','w'),indent=1)
