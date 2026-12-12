"""Descriptive jackknife sensitivity of paired average precision at 965ea0c. No model selection."""
import csv, statistics as stats, sys
from pathlib import Path
source=Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
with open('Leave-one-out.csv','w',newline='',encoding='utf-8') as output:
 w=csv.writer(output)
 w.writerow(['dataset','omitted_unit','unit_delta_AP','n_all','mean_AP_difference_all','mean_AP_difference_if_omitted'])
 for file,key,tag,lbl,N in [('device.csv','task','Joint gain','SMD',28),('skab/paired_file.csv','file','C minus sync','SKAB',33)]:
  with open(source/file,encoding='utf-8-sig') as f:
   data=[(r[key],float(r['AP'])) for r in csv.DictReader(f) if r['estimate']==tag]
  assert len(data)==len({k for k,v in data})==N
  mu=stats.mean(v for k,v in data)
  loo=[]
  for k,v in data:
   val=stats.mean(b for a,b in data if a!=k)
   w.writerow([lbl,k,v,N,mu,val])
   loo.append(val)
  print(lbl,mu,min(loo),max(loo))
