"""Download the public CC0 NeoJaundice archive and verify its source checksum."""
import argparse,hashlib,json,urllib.request,zipfile
from pathlib import Path

def download(destination):
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    with urllib.request.urlopen('https://api.figshare.com/v2/articles/22302559') as r:meta=json.load(r)
    item=next(x for x in meta['files'] if x['name']=='NeoJaundice.zip')
    urllib.request.urlretrieve(item['download_url'],destination)
    h=hashlib.md5()
    with destination.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    if h.hexdigest()!=item['computed_md5']:raise ValueError('Downloaded archive checksum mismatch')
    destination.with_suffix('.source.json').write_text(json.dumps(meta,indent=2))
    print('Verified',destination,'license',meta['license']['name'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='data/NeoJaundice.zip');a=p.parse_args();download(a.out)
