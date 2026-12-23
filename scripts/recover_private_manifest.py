"""Recover exact private manifest bytes from the original private Stage 3 CSV."""
import argparse,hashlib
from pathlib import Path
import pandas as pd
EXPECTED='348275b5bd9fb491e01248a77270553032a66f44d6abd2c1a076056818e27cfb'
p=argparse.ArgumentParser();p.add_argument('audit',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
d=pd.read_csv(a.audit,dtype=str,keep_default_na=False,encoding='utf-8-sig')
b=d.loc[:,:'corrected_group'].sort_values('image_id').to_csv(index=False).encode('utf-8')
if hashlib.sha256(b).hexdigest()!=EXPECTED:raise SystemExit('Checksum mismatch; did not write.')
if a.output.exists():raise SystemExit('Output already exists; refusing overwrite.')
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_bytes(b)
print('Recovered and verified private manifest. Do not commit it.')
