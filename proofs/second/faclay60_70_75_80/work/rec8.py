import sys; sys.path[:0]=['work','.']
from record import *
B={'75':('2387590.5','2393456.5','AKV-75-01',411534),'80':('2063346.5','2069097.5','AKV-80-01',0)}
for a in sys.argv[1:]:
    n,b,k=a.split(':'); lo,up,nm,_=B[n]; r=json.load(open('results/faclay%s.json'%n)); how=r['how'].split('; the final multipliers')[0]
    rec('faclay'+n,float(b),'rigorous',how+'; the final multipliers come from a spectral bundle method started from the first-order solution',
     'cut validity checked for all %s cuts by an independent script; the identity value-bound=y^T M y+N mu+slacks checked on the best order and 6 random orders; bound evaluated in rational arithmetic'%format(int(k),','),
     notes='The layout value equals the best value published for %s (Hungerlaender, optimization-online 2014/09/4548, comparison tables: lower %s, upper %s%s), so the layout itself is not a new value; the lower bound is above the published one.'%(nm,lo,up,'; MINLPLib carries a constant 0.5 smaller' if n=='75' else ''))
