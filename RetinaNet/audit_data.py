"""Read-only annotation and duplicate audit; use the original DenseNet Python for SciPy."""
import csv
import hashlib
import json
import io
from collections import Counter,defaultdict
from zipfile import ZipFile
from PIL import Image, ImageDraw
import numpy as np
from scipy.fft import dctn
from audit_inference import OUT, ROOT, ARCHIVE, CLASSES, require

SOURCE=next((ROOT/'results/_dataset').glob('*/train/_annotations.coco.json'))


def write(name,records):
    with (OUT/name).open('x',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def main():
    meta=json.loads(SOURCE.read_bytes())
    coco={a['id']:a for a in meta['annotations']}
    cat={r['id']:r['name'] for r in meta['categories']}
    with ZipFile(ARCHIVE) as z:
        def read(n):
            return list(csv.DictReader(io.StringIO(z.read('metadata/'+n+'.csv').decode('utf-8-sig'))))
        images=read('images')
        objects=read('instances')
        rows={(r['image_id'],int(r['line'])):r for r in objects}
        area={int(r['annotation_id']):r for r in read('areas')}
        for name,table,fields in [('images',images,['image_id','filename','scene_id','split','sha256']),
                                    ('objects',objects,['image_id','annotation_id','class_id','scene_id','split','label'])]:
            with (ROOT/f'roi_experiment/quality_v1/{name}_deduplicated.csv').open(encoding='utf8') as f:
                original=list(csv.DictReader(f))
            def keys(table):
                return sorted(tuple(r[k] for k in fields) for r in table)
            require(keys(table)==keys(original),name)
        details=[]; thumbs=[]; digests=set(); gray=0; errors=[]; empty=0
        flips=[(1,1),(1,-1),(-1,1),(-1,-1)]
        for im in images:
            s,i=im['split'],im['image_id']
            blob=z.read(f'images/{s}/{i}.jpg')
            require(hashlib.sha256(blob).hexdigest()==im['sha256'] and blob==(SOURCE.parent/im['filename']).read_bytes(),i)
            pic=Image.open(io.BytesIO(blob)).convert('RGB')
            require(pic.size==(640,640),i)
            pixels=np.asarray(pic)
            gray+=int(np.array_equal(pixels[:,:,0],pixels[:,:,1]) and np.array_equal(pixels[:,:,1],pixels[:,:,2]))
            digests.add(hashlib.sha256(pixels.tobytes()).hexdigest())
            thumbs.append(np.asarray(pic.convert('L').resize((32,32),Image.Resampling.LANCZOS)))
            lines=z.read(f'labels/{s}/{i}.txt').decode().splitlines()
            empty+=int(not lines)
            for j,line in enumerate(lines,1):
                r=rows[i,j]; aid=int(r['annotation_id']); a=coco[aid]
                k,*values=map(float,line.split())
                require(k==int(k)==int(r['class_id']) and 0<=k<5 and a['category_id']==k+1 and
                        cat[k+1]==r['label']==CLASSES[int(k)] and a['image_id']==int(i) and r['split']==s,aid)
                poly=np.array(values).reshape(-1,2)*640
                raw=np.array(a['segmentation'][0]).reshape(-1,2)
                if np.array_equal(raw[0],raw[-1]):raw=raw[:-1]
                require(np.allclose(poly,raw,rtol=0,atol=1e-7) and poly.min()>=0 and poly.max()<=640,aid)
                x,y=poly.min(0); w,h=poly.max(0)-poly.min(0)
                require(min(w,h)>0,aid)
                errors.append(float(np.abs(np.array([x,y,w,h])-a['bbox']).max()))
                details.append(dict(id=aid,image=i,scene=im['scene_id'],split=s,label=r['label'],x=x,y=y,w=w,h=h,
                    fraction=w*h/640**2,aspect=max(w/h,h/w),short=min(w,h),
                    fill=float(area[aid]['mask_pixels'])/(w*h),flags=area[aid]['flags']))
        require(len(details)==len(rows)==6303 and len(images)==3153,'counts')
        write('geometry.csv',details)
        print('grayscale,unique decoded,empty,max box rounding',gray,len(digests),empty,max(errors))
        for field in ('source_name','sha256','scene_id'):
            groups=defaultdict(set)
            for r in images:groups[r[field]].add(r['split'])
            print(field,len(groups),sum(len(x)>1 for x in groups.values()))
        summary=[]
        for s in ['train','val','test','all']:
            for name in CLASSES+['ALL']:
                part=[r for r in details if (s=='all' or r['split']==s) and (name=='ALL' or r['label']==name)]
                a=np.array([r['fraction'] for r in part])
                summary.append(dict(split=s,label=name,objects=len(part),images=len(set(r['image'] for r in part)),
                    scenes=len(set(r['scene'] for r in part)),median_pct=round(np.median(a)*100,3),
                    p90_pct=round(np.percentile(a,90)*100,3),max_pct=round(max(a)*100,3),
                    over25=int((a>=.25).sum()),over50=int((a>=.5).sum()),over75=int((a>=.75).sum()),
                    under1=int((a<.01).sum()),elongated=sum('elongated' in r['flags'] for r in part),
                    thin=sum('thin' in r['flags'] for r in part),
                    sparse=sum(r['fill']<.1 for r in part)))
        write('geometry_summary.csv',summary)
        # Compare all image pairs, including brightness-normalized flipped views.
        t=np.array(thumbs,dtype=float)
        hashes=[]
        for v,h in flips:
            a=dctn(t[:,::v,::h],axes=(1,2),norm='ortho')[:,:8,:8].reshape(len(t),64)[:,1:]
            bits=a>np.median(a,axis=1,keepdims=True)
            hashes.append(np.packbits(bits,axis=1).copy().view(np.uint64).ravel())
        hashes=np.array(hashes)
        candidates=[]; original_pairs=0
        for j,im in enumerate(images):
            dist=np.bitwise_count(hashes[:,j+1:]^hashes[0,j])
            original_pairs+=int((dist[0]<=4).sum())
            for offset in np.flatnonzero(dist.min(axis=0)<=8):
                k=int(j+1+offset); other=images[k]; f=int(dist[:,offset].argmin()); v,h=flips[f]
                corr=np.corrcoef(t[j].ravel(),t[k,::v,::h].ravel())[0,1]
                candidates.append(dict(a=im['image_id'],b=other['image_id'],split_a=im['split'],split_b=other['split'],
                    transform=['none','horizontal','vertical','both'][f],distance=int(dist[f,offset]),corr=round(corr,5)))
        write('pairs.csv',sorted(candidates,key=lambda r:-r['corr']))
        cross=[r for r in candidates if r['split_a']!=r['split_b']]
        print('original <=4, flip<=8, cross<=8,cross<=4',original_pairs,len(candidates),len(cross),sum(r['distance']<=4 for r in cross))
        print(sorted(cross,key=lambda r:-r['corr'])[:8])
        if cross:
            gallery=Image.new('RGB',(800,8*220),'#122538')
            for j,r in enumerate(sorted(cross,key=lambda r:-r['corr'])[:16]):
                x,y=j%2*400,j//2*220
                for pos,side in enumerate(('a','b')):
                    p=Image.open(io.BytesIO(z.read(f"images/{r['split_'+side]}/{r[side]}.jpg")))
                    gallery.paste(p.resize((198,198)),(x+pos*200,y))
                ImageDraw.Draw(gallery).text((x+3,y+199),f"{r['a']} {r['split_a']} vs {r['b']} {r['split_b']}   d={r['distance']}  corr={r['corr']}",font_size=13)
            gallery.save(OUT/'cross_split.jpg',quality=92)


if __name__=='__main__':
    main()
