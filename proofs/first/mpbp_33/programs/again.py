"""repeats one solve of pgrid.py exactly.  python work/again.py NN TARGET THRESHOLDS T S BITS SEED SECONDS"""
import sys; sys.path[:0]=['work','.']
from pgrid import *
n,cut,V,T,S,b,s,tl=sys.argv[1],float(sys.argv[2]),[float(v) for v in sys.argv[3].split(',')],int(sys.argv[4]),int(sys.argv[5]),sys.argv[6],int(sys.argv[7]),float(sys.argv[8])
r=leaf(n,V,cut,[[T,T],[S,S]],[[4,b]],False,tl,s,'again'); print(b,s,r,flush=True)
