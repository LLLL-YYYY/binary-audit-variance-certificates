from pathlib import Path
import gzip
P=Path(__file__).resolve().parent
for kind in ['confirm','old']:
 files=sorted((P/'round3/results/records').glob(kind+'_*.csv.gz'))
 if files:
  rows=[];header=None
  for f in files:
   b=gzip.decompress(f.read_bytes()).splitlines(keepends=True)
   if header is None:header=b[0]
   assert header==b[0]
   rows.extend(b[1:])
  (P/'round3/results'/f'{kind}_0.csv').write_bytes(header+b''.join(rows))
for f in (P/'round3/results/records').glob('symmetrization*.csv.gz'):
 (P/'round3/results'/f.name.removesuffix('.gz')).write_bytes(gzip.decompress(f.read_bytes()))
for f in (P/'round4/results/records').glob('*.csv.gz'):
 (P/'round4/results'/f.name.removesuffix('.gz')).write_bytes(gzip.decompress(f.read_bytes()))
