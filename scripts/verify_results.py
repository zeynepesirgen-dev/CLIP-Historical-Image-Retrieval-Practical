"""Verify published annotations and paired metrics using saved ranks; no models needed."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parents[1]
d=pd.read_csv(root/'data/split_assignments.csv',dtype=str)
q=pd.read_csv(root/'data/queries.csv',dtype=str)
assert d.image_id.is_unique and q.query_id.is_unique
assert d.groupby('split').size().to_dict()=={'train':119,'val':20,'test':24}
assert d.groupby('corrected_group').split.nunique().max()==1
assert d.groupby('page_group').split.nunique().max()==1
assert q.groupby('split').size().to_dict()=={'val':14,'test':12}
for row in q.itertuples():
    ids=set(d.loc[d.split==row.split,'image_id'])
    assert set(row.relevant_image_ids.split('|')).issubset(ids)
expected=(root/'data/manifest_checksum.txt').read_text().splitlines()[1].split()[0]
assert hashlib.sha256((root/'data/queries.csv').read_bytes()).hexdigest()==expected
p=pd.read_csv(root/'results/paired_comparison.csv')
r=pd.read_csv(root/'results/per_query_ranks.csv')
key=['model','caption_mode','split','condition','direction','relevance']
assert len(p)==64
for k,g in r.groupby(key):
    row=p.set_index(key).loc[k]
    rank=g['rank'].to_numpy()
    assert len(g)==row.n_queries and len(g.query_image_id.unique())==row.n_queries
    assert (rank>=1).all() and (rank<=row.n_candidates).all()
    assert np.isclose(np.mean(1/rank),row.MRR)
    for top in [1,5,10]:assert np.isclose(np.mean(rank<=top),row[f'R@{top}'])
assert r.query('rank>1').reset_index(drop=True).equals(pd.read_csv(root/'results/failure_cases.csv'))
i=pd.read_csv(root/'results/independent_queries.csv')
assert len(i)==10 and (i.groupby('split').n_queries.nunique()==1).all()
# Independent rankings are unavailable for all models, so only structural/aggregate checks.
for row in i.to_dict('records'):
    assert row['n_queries']=={'val':14,'test':12}[row['split']]
    assert row['n_candidates']=={'val':20,'test':24}[row['split']]
    assert 0<=row['R@1']<=row['R@5']<=row['R@10']<=1
    assert 0<=row['MRR']<=1
    for top in [1,5,10]:assert np.isclose(row[f'R@{top}']*row['n_queries'],round(row[f'R@{top}']*row['n_queries']))
print('Verified 163 split records, 26 query labels, 64 paired metric rows and saved failure ranks.')
print('Independent aggregate rows structurally validated; full per-query ranks not available for all models.')
