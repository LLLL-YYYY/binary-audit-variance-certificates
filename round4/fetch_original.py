import urllib.request,hashlib
from pathlib import Path
p=Path(__file__).resolve().parent/'original_data'/'forest.npz'
p.parent.mkdir(exist_ok=True)
b=p.read_bytes() if p.exists() else urllib.request.urlopen('https://drive.google.com/uc?export=download&id=1Vqi1wSmVnWh_2lLQuDwrhkGcipvoWBc0',timeout=60).read()
assert hashlib.sha256(b).hexdigest()=='9708f3be14850a55d03f88dad235c87b4a3b6c6e8cb81173cc580de8f7386ade'
if not p.exists():p.write_bytes(b)
print(len(b),hashlib.sha256(b).hexdigest())
