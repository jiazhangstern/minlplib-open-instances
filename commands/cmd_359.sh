# recorded: ex8_1_5
cd .; sed -i '' "s/Q(1,3); LIM=Q('-1.03164')/Q('0.333333333333333'); LIM=Q('-1.0316285')/; s/(4\*Q(1,3))/(4*c6)/; s/+Q(81,3))/+81*c6)/; s/(1.03164-1.031628453)/(1.0316285-1.031628453)/" ex815.py; grep -n "Q(1,3)\|Q(81,3)" ex815.py; perl -e 'alarm 55; exec @ARGV' .venv/bin/python -W ignore ex815.py | grep -v ^first && .venv/bin/python -W ignore - <<'E' 2>&1 | grep -v ^first
from ledger import *
r=rec('ex8_1_5',-1.0316285,'exact','Six-hump camel function in two free variables. Exact rational arithmetic, no solver (ex815.py): outside |x|<=3, |y|<=2 the objective is bounded below by a sum of one-variable polynomials that stays above the limit; inside, boxes with natural and mean-value interval bounds. Replaces an earlier SCIP result that depended on the random seed.')
print({k:r[k] for k in r})
E
grep -v ^first runs/w2/pw28_w.log | tail -4 | cut -c1-230; date
