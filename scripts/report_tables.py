"""Recreate report tables from saved numerical results."""
import argparse
from pathlib import Path
import pandas as pd
p=argparse.ArgumentParser();p.add_argument('--results',default='results');p.add_argument('--output',default='local_runs/tables');a=p.parse_args()
r=Path(a.results);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
paired=pd.read_csv(r/'paired_comparison.csv');ind=pd.read_csv(r/'independent_queries.csv')
ind[ind.split=='test'].round(4).to_csv(out/'independent_test.csv',index=False)
ind[ind.split=='val'].round(4).to_csv(out/'independent_val.csv',index=False)
paired.query("split=='test' and condition=='clean'").round(4).to_csv(out/'paired_test.csv',index=False)
paired.groupby(['split','model','caption_mode','relevance','condition'],as_index=False).MRR.mean().round(5).to_csv(out/'paired_mean_mrr.csv',index=False)
print('Report tables:',out)
