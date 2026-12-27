import json,hashlib,urllib.request,zipfile,io
from pathlib import Path
P=Path(__file__).resolve().parents[1]/'data'
manifest=json.loads((P/'pinned_round3_sources.json').read_text())
for k,v in manifest.items():
 p=P/(k+'.zip')
 b=p.read_bytes() if p.exists() else urllib.request.urlopen(v['url'],timeout=60).read()
 assert hashlib.sha256(b).hexdigest()==v['sha256'],k
 with zipfile.ZipFile(io.BytesIO(b)) as z:assert z.testzip() is None
 if not p.exists():p.write_bytes(b)
 print(k,len(b),v['sha256'])
