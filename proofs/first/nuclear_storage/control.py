"""Controls: damaged certificates that would claim a value below the best known point must not be proved.   control.py CERT.pkl BEST NAME
 A: C0 lowered so that the claim is BEST-.001;  B: every S_t of steps 1..T-1 scaled by 1.3 and C0 lowered the same way.  C: see below"""
import sys,os,pickle,subprocess,copy; HERE=os.path.dirname(os.path.abspath(__file__)); cert,best,nm=sys.argv[1],float(sys.argv[2]),sys.argv[3]; z=pickle.load(open(cert,'rb')); U=.01
if z['iv'][-1][0]>best:      # certificate only for k_T >= KLO > BEST: C: the lowest slices are extended down to BEST-.002 (.004, .008), so that the best known loading lies in the graph; the proved value must then be at least BEST
    for dn in (.002,.004,.008):
        y=copy.deepcopy(z); lo=best-dn; KL=z['iv'][-1][0]
        for e in y['iv']: e[0]=lo
        for a in y['act']:
            if a['k0']<=KL: a['k0']=lo
        f=cert+'.ctl.pkl'; pickle.dump(y,open(f,'wb')); r=subprocess.run([sys.executable,HERE+'/verify.py',f,'2e-4','2',nm],capture_output=True,text=True); o=[l for l in r.stdout.split('\n') if l.startswith('PROVED')]
        print('C %.3f'%dn,'result:',o[0] if o else 'NOT proved: '+(r.stderr.strip().split('\n') or ['?'])[-1])
        if o: assert float(o[0].split('k_T <= ')[1].split()[0])>best
        for q in (f,f+'.v.npy'):
            if os.path.exists(q): os.remove(q)
    print('controls passed: nothing below',best,'was proved'); sys.exit()
r=subprocess.run([sys.executable,HERE+'/verify.py',cert,'2e-4','2',nm],capture_output=True,text=True).stdout.split('certificate value ')[1]; val=float(r.split()[0]); print('certificate value',val)
for tag in 'AB':
    y=copy.deepcopy(z); y['g'][0]-=(val-(best-.001))/U
    if tag=='B': nb=len(z['kn'])+2; y['g'][1+nb:]*=1.3
    f=cert+'.ctl.pkl'; pickle.dump(y,open(f,'wb')); r=subprocess.run([sys.executable,HERE+'/verify.py',f,'2e-4','2',nm],capture_output=True,text=True); o=[l for l in r.stdout.split('\n') if l.startswith('PROVED')]
    print(tag,'result:',o[0] if o else 'NOT proved: '+(r.stderr.strip().split('\n') or ['?'])[-1]); 
    if o: assert float(o[0].split('certificate value ')[1].split()[0])>best
    for q in (f,f+'.v.npy'):
        if os.path.exists(q): os.remove(q)
print('controls passed: nothing below',best,'was proved')
