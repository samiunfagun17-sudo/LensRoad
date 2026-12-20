"""Unmodified checkpoint, validation and external pictures only. Cache after native NMS."""
import hashlib
import io
import csv
import json
from zipfile import ZipFile
from PIL import Image, ImageOps
from replay import ROOT, HERE, ARCHIVE, WEIGHTS, checksum, require
from predict import load_model, predict, annotate, CLASSES

OUT=HERE/'results/audit_v2'


def save(path,obj):
    with path.open('x',encoding='utf8') as f:
        json.dump(obj,f,indent=2)


def run():
    import torch, torchvision
    from torchvision.transforms.functional import to_tensor
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    require(checksum(ARCHIVE)=='e8fd4d264d5b21a98bf632bd95d035383375e6d6cb5d464a8ddda00597485f2f','wrong archive')
    require(checksum(WEIGHTS)=='54d7acf42a2bfdecc30423fa677d71d23d5e3d258057d450a66baeaded1346ad','wrong model')
    cache=OUT/'val'
    cache.mkdir(parents=True,exist_ok=True)
    model,device=load_model(WEIGHTS,.25)
    config=dict(torch=torch.__version__,torchvision=torchvision.__version__,model=checksum(WEIGHTS),
                transform=str(model.transform),nms=model.nms_thresh,limit=model.detections_per_img,
                topk=model.topk_candidates,anchors=model.anchor_generator.sizes,ratios=model.anchor_generator.aspect_ratios,
                classes=CLASSES,classification_channels=model.head.classification_head.num_classes)
    print(config,flush=True)
    if not (OUT/'model.json').exists():
        save(OUT/'model.json',config)
    for index,path in enumerate(sorted(p for p in (ROOT/'test_images').rglob('*') if p.is_file() and
                                    p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp','.webp','.tiff','.tif'})):
        dest=OUT/f'external_{index}.json'
        if dest.exists():
            continue
        with Image.open(path) as im:
            rgb=ImageOps.exif_transpose(im).convert('RGB')
        model.score_thresh=.25
        original=predict(model,device,rgb)
        print(path.name,original,flush=True)
        annotate(rgb,original).save(OUT/f'external_{index}.png')
        # Counterfactuals are reported separately. Never overwrite the original result.
        variants={}
        for name,im in [('original',rgb),('gray',rgb.convert('L').convert('RGB')),
                        ('square',rgb.resize((640,640))),('gray_square',rgb.convert('L').resize((640,640)).convert('RGB'))]:
            with torch.inference_mode():
                x=to_tensor(im)
                transformed=model.transform([x])[0].image_sizes[0]
            variants[name]=dict(input=im.size,resized_hw=transformed,rows=predict(model,device,im))
        save(dest,dict(name=path.name,sha256=checksum(path),variants=variants))
    model.score_thresh=.001
    with ZipFile(ARCHIVE) as z:
        def rows(n):
            return csv.DictReader(io.StringIO(z.read('metadata/'+n+'.csv').decode('utf-8-sig')))
        images={r['image_id']:r for r in rows('images') if r['split']=='val'}
        labels={(r['image_id'],int(r['line'])):r for r in rows('instances') if r['split']=='val'}
        require(len(images)==316 and len(labels)==620,'split mismatch')
        for j,i in enumerate(sorted(images)):
            dest=cache/f'{i}.json'
            if dest.exists():
                require(json.loads(dest.read_text())['image']==images[i],i)
                continue
            data=z.read(f'images/val/{i}.jpg')
            require(hashlib.sha256(data).hexdigest()==images[i]['sha256'],i)
            gt=[]
            for k,line in enumerate(z.read(f'labels/val/{i}.txt').decode().splitlines(),1):
                c,*xy=map(float,line.split())
                ref=labels[i,k]
                require(c==int(ref['class_id']) and CLASSES[int(c)]==ref['label'],ref)
                x,y=xy[::2],xy[1::2]
                box=(torch.tensor([min(x),min(y),max(x),max(y)])*640).tolist()
                gt.append(dict(label=ref['label'],xyxy=box,annotation_id=int(ref['annotation_id'])))
            with Image.open(io.BytesIO(data)) as im:
                pred=predict(model,device,im.convert('RGB'))
            save(dest,dict(image=images[i],gt=gt,pred=pred))
            if j%25==0:print(j+1,'of 316',flush=True)
    print('Validation complete')


if __name__=='__main__':
    run()
