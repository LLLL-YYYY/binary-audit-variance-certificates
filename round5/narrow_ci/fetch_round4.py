import json,hashlib,urllib.request,zipfile,io
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parents[2]/'data'
def run(item):
 k,v=item;p=P/(k+'.zip');b=p.read_bytes() if p.exists() else urllib.request.urlopen(v['url'],timeout=60).read()
 assert hashlib.sha256(b).hexdigest()==v['sha256'],k
 with zipfile.ZipFile(io.BytesIO(b)) as z:assert z.testzip() is None
 if not p.exists():p.write_bytes(b)
 print(k,len(b),flush=True)
with ThreadPoolExecutor(5) as p:list(p.map(run,json.loads((P/'pinned_round4_sources.json').read_text()).items()))
