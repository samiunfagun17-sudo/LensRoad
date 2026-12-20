"""Offline inference only; reconstruct the archived polygon-to-box protocol."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
from predict import CLASSES, HERE, load_model, predict

ROOT = HERE.parent
OUT = HERE/'results'/'audit_v1'
ARCHIVE = ROOT.parent/'LensRoad_backup_20261220/segmentation_experiment/generated_v1/lensroad_yolo.zip'
WEIGHTS = HERE/'best (1).pth'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def main(archive):
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    require(checksum(archive)=='e8fd4d264d5b21a98bf632bd95d035383375e6d6cb5d464a8ddda00597485f2f','archive version')
    require(checksum(WEIGHTS)=='54d7acf42a2bfdecc30423fa677d71d23d5e3d258057d450a66baeaded1346ad','weights version')
    cache = OUT/'predictions'
    cache.mkdir(parents=True,exist_ok=True)
    with ZipFile(archive) as z:
        def records(name):
            return list(csv.DictReader(io.StringIO(z.read('metadata/'+name+'.csv').decode('utf-8-sig'))))
        images = records('images')
        instances = records('instances')
        for kind,rows in [('images',images),('objects',instances)]:
            with (ROOT/'roi_experiment/quality_v1'/f'{kind}_deduplicated.csv').open(encoding='utf-8-sig') as f:
                local=list(csv.DictReader(f))
            keys=['image_id','scene_id','split','filename']+(['sha256'] if kind=='images' else ['class_id','annotation_id'])
            def identities(rs):
                return sorted(tuple(r[k] for k in keys) for r in rs)
            require(identities(rows)==identities(local),kind)
        for split,n,m in [('train',2521,5065),('val',316,620),('test',316,618)]:
            require(sum(x['split']==split for x in images)==n and sum(x['split']==split for x in instances)==m,split)
        lookup = {r['image_id']:r for r in images if r['split']=='test'}
        targets = {(r['image_id'],int(r['line'])):r for r in instances if r['split']=='test'}
        model,device=load_model(WEIGHTS,.001)
        for index,i in enumerate(sorted(lookup)):
            dest=cache/f'{i}.json'
            if dest.exists():
                require(json.loads(dest.read_text())['image']==lookup[i],dest)
                continue
            data=z.read(f'images/test/{i}.jpg')
            require(hashlib.sha256(data).hexdigest()==lookup[i]['sha256'],i)
            gt=[]
            for j,line in enumerate(z.read(f'labels/test/{i}.txt').decode().splitlines(),1):
                c,*xy=map(float,line.split())
                r=targets[i,j]
                require(int(r['class_id'])==c and CLASSES[int(c)]==r['label'],r)
                x,y=xy[::2],xy[1::2]
                box=(torch.tensor([min(x),min(y),max(x),max(y)])*640).tolist()
                gt.append(dict(annotation_id=int(r['annotation_id']),label=r['label'],xyxy=box))
            with Image.open(io.BytesIO(data)) as im:
                require(im.size==(640,640),i)
                pred=predict(model,device,im.convert('RGB'))
            tmp=dest.with_suffix('.part')
            with tmp.open('x') as f:
                json.dump(dict(image=lookup[i],gt=gt,pred=pred),f)
            tmp.rename(dest)
            if index%20==0:
                print(index+1,'of',len(lookup),flush=True)
        print('Completed test inference',len(lookup))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--archive',type=Path,default=ARCHIVE)
    main(cli.parse_args().archive)
