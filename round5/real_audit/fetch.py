import urllib.request,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
for key,item in json.loads((R/'sources.json').read_text()).items():
 p=R/'raw'/f'{key}.parquet'; p.parent.mkdir(exist_ok=True)
 url=f"https://huggingface.co/datasets/bay-calibration-llm-evaluators/{key}-annotated-latest/resolve/{item['revision']}/data/train-00000-of-00001.parquet"
 if not p.exists():p.write_bytes(urllib.request.urlopen(url,timeout=90).read())
 assert p.stat().st_size==item['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==item['sha256']
 print(key, url, item['sha256'])
