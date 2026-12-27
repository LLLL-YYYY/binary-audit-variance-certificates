import json,hashlib,urllib.request,zipfile,io
from pathlib import Path
P=Path(__file__).resolve().parents[1]/'data'
for manifest in ('pinned_round3_sources.json','pinned_round4_sources.json'):
 for k,v in json.loads((P/manifest).read_text()).items():
  p=P/(k+'.zip');b=p.read_bytes() if p.exists() else urllib.request.urlopen(v['url'],timeout=60).read()
  assert hashlib.sha256(b).hexdigest()==v['sha256'],k
  with zipfile.ZipFile(io.BytesIO(b)) as z:assert z.testzip() is None
  if not p.exists():p.write_bytes(b)
  print(k,len(b))
