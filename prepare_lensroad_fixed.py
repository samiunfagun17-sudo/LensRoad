"""Run from D:\\263\\LensRoad. Standard library only. No source files are edited."""
from pathlib import Path
from collections import Counter
from zipfile import ZipFile, ZIP_STORED
import csv,io,json,hashlib,math,os,tempfile

def check(ok,msg):
    if not ok: raise ValueError(msg)

def build(root):
    meta=root/'roi_experiment'/'prepared_v2'
    source=root/'results'/'_dataset'/'Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation'/'train'
    def rows(name):
        with (meta/name).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    audit=meta.parent/'quality_v1'
    if all((audit/n).is_file() for n in ('images_deduplicated.csv','objects_deduplicated.csv')):
        meta=audit
        print('Using quality_v1 deduplicated manifests')
        images,objects=rows('images_deduplicated.csv'),rows('objects_deduplicated.csv')
    else:
        print('Using prepared_v2, checking exact duplicates in memory')
        images,objects=rows('images.csv'),rows('objects.csv')
        first={}; remove=set()
        def signature(key):
            return sorted((r['label'],tuple(json.loads(r['bbox']))) for r in objects if r['image_id']==key)
        for r in sorted(images,key=lambda v:int(v['image_id'])):
            keep=first.setdefault(r['sha256'],r)
            if keep is r:continue
            a,b=keep['image_id'],r['image_id']
            check(a!=b and keep['split']==r['split'] and signature(a)==signature(b),
                  f'Conflicting duplicate IDs, annotations or split: {a}, {b}')
            print('Duplicate:',b,'keeping:',a)
            remove.add(b)
        images=[r for r in images if r['image_id'] not in remove]
        objects=[r for r in objects if r['image_id'] not in remove]
    for label,records,expected in [('Images',images,dict(train=2521,val=316,test=316)),
                                  ('Objects',objects,dict(train=5065,val=620,test=618))]:
        actual=dict(Counter(r['split'] for r in records))
        print(label,actual)
        check(actual==expected,f'{label} split differs: expected {expected}, got {actual} in {meta}')
    check({r['image_id'] for r in images}=={r['image_id'] for r in objects},'Image and object IDs disagree')
    by_id={}; scenes={}; seen=set()
    for i in images:
        key=i['image_id']
        check(key.isdigit() and key not in by_id,'Invalid or repeated image ID')
        check(i['sha256'] not in seen,'Duplicate image hash')
        seen.add(i['sha256'])
        check(scenes.setdefault(i['scene_id'],i['split'])==i['split'],'Scene crosses splits')
        by_id[key]=i
    buf=io.StringIO(newline='')
    w=csv.writer(buf)
    w.writerow(['image_id','annotation_id','scene_id','split','class_id','bbox','crop_bounds'])
    ids=set()
    for r in objects:
        im=by_id[r['image_id']]
        check(all(r[k]==im[k] for k in ('filename','scene_id','split')),'Manifest mismatch')
        aid=r['annotation_id']
        check(aid.isdigit() and aid not in ids,'Invalid annotation ID')
        ids.add(aid)
        check(int(r['class_id']) in range(5) and ['Cracks','Damaged_Asphalt','Open_Manhole','Potholes','Water_Filled_Potholes'][int(r['class_id'])]==r['label'],'Unexpected class mapping')
        if im['split']=='test': continue
        x,y,b,h=json.loads(r['bbox'])
        check(b>0 and h>0 and all(map(math.isfinite,[x,y,b,h])),'Invalid box')
        w.writerow([r[k] for k in ['image_id','annotation_id','scene_id','split','class_id','bbox','crop_bounds']])
    dest=root.parent/'LensRoad_ROI_V2.zip'
    check(not dest.exists(),f'Already exists: {dest}. Keep the existing ZIP or rename it before rebuilding.')
    with tempfile.NamedTemporaryFile(dir=root.parent,delete=False) as f: tmp=Path(f.name)
    try:
        with ZipFile(tmp,'w',ZIP_STORED) as z:
            z.writestr('lensroad_roi_v2.csv',buf.getvalue())
            count=0
            for key,im in by_id.items():
                if im['split']=='test': continue
                path=(source/im['filename']).resolve()
                check(path.is_relative_to(source.resolve()),'Invalid source path')
                data=path.read_bytes()
                check(hashlib.sha256(data).hexdigest()==im['sha256'],f'Image changed: {path}')
                z.writestr('roads/'+key+path.suffix.lower(),data)
                count+=1
                if count%500==0:print('Verified',count,'images',flush=True)
        with ZipFile(tmp) as z:check(z.testzip() is None and len(z.namelist())==2838,'ZIP verification failed')
        os.rename(tmp,dest)
    finally:tmp.unlink(missing_ok=True)
    print('READY: 2837 images | 5685 objects | train + validation only')
    print(dest)
if __name__=='__main__':build(Path.cwd())
