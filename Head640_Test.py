"""RetinaNet Head640, test inference only. Run with the project's PyTorch interpreter."""
import json,zipfile,io,sys,os,tempfile,hashlib,webbrowser,shutil,base64,csv
from pathlib import Path
from PIL import Image
import numpy as np
from html import escape
from collections import Counter
ROOT=Path.cwd() if (Path.cwd()/'results/_dataset').is_dir() else Path(__file__).resolve().parent
THRESHOLD=.001
DIGEST="60a3f54d9a18600ab6002165fbbea019260c05ce04f3f8148e01ba7229de0165"
LABELS=['Cracks','Damaged_Asphalt','Open_Manhole','Potholes','Water_Filled_Potholes']
SOURCE=ROOT/'results'/'_dataset'/'Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation'/'train'
def check(ok,msg):
    if not ok:raise ValueError(msg)
def dump(p,data):
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=True,allow_nan=False),encoding='utf8')
    temp.replace(p)
def table(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(rows)
def photo(item):
    with Image.open(SOURCE/item['file']) as im:return im.convert('RGB')
def worker(plan):
    import torch
    from torchvision.models.detection import retinanet_resnet50_fpn_v2
    from torchvision.transforms.functional import to_tensor
    torch.set_num_threads(2)
    ck=torch.load(io.BytesIO(plan['w']),map_location='cpu',weights_only=True)
    check(ck['epoch']==17 and ck['extra']==5 and ck['classes']==LABELS,'Wrong detector')
    model=retinanet_resnet50_fpn_v2(weights=None,weights_backbone=None,num_classes=6,min_size=640,max_size=1024,score_thresh=THRESHOLD,detections_per_img=100)
    model.load_state_dict(ck['weights']);del ck
    model.eval()
    with torch.inference_mode():
        for i,(k,item) in enumerate(plan['items'].items(),1):
            target=Path(plan['cache'])/(k+'.json')
            if target.exists():continue
            pred=model([to_tensor(photo(item))])[0]
            rows=[]
            for label,score,box in zip(pred['labels'].tolist(),pred['scores'].tolist(),pred['boxes'].tolist()):
                if 1<=label<=5 and score>=THRESHOLD and box[2]>box[0] and box[3]>box[1]:
                    rows.append(dict(retina=LABELS[label-1],score=score,box=box))
            dump(target,rows)
            if i==1 or i%10==0 or i==len(plan['items']):print('RetinaNet',i,'/',len(plan['items']),flush=True)
def iou(a,b):
    ix=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return ix/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-ix)
def measure(data):
    # COCO-style all-area AP for ordinary, non-crowd boxes. 101 recall points.
    rows=[];mat=np.zeros((6,6),int)
    for i,label in enumerate(LABELS):
        records=[];truth={}
        for k,r in data.items():
            truth[k]=[g['box'] for g in r['gt'] if g['label']==label]
            records.extend((p['score'],k,[iou(p['box'],b) for b in truth[k]]) for p in r['pred'] if p['retina']==label)
        n=sum(map(len,truth.values()))
        records.sort(key=lambda x:-x[0])
        aps=[]
        for u in range(50,96,5):
            used=set();hits=[]
            for score,k,ov in records:
                v,j=max(((v,j) for j,v in enumerate(ov) if (k,j) not in used),default=(0,-1))
                hits.append(v>=u/100)
                if hits[-1]:used.add((k,j))
            cs=np.cumsum(hits)
            pre=cs/np.arange(1,len(hits)+1)
            env=np.r_[np.maximum.accumulate(pre[::-1])[::-1],0.]
            aps.append(float(env[np.searchsorted(cs/n,np.linspace(0,1,101))].mean()))
            if u==50:
                count=sum(x[0]>=.25 for x in records);tp=sum(hits[:count])
        rows.append([label,tp,count-tp,n-tp,tp/max(1,count),tp/n,2*tp/(count+n),aps[0],sum(aps)/10])
    for r in data.values():
        gt=r['gt'];free=set(range(len(gt)));extra=[]
        for p in sorted(r['pred'],key=lambda p:-p['score']):
            if p['score']<.25:continue
            i=LABELS.index(p['retina'])
            v,j=max(((iou(p['box'],gt[j]['box']),j) for j in free if gt[j]['label']==p['retina']),default=(0,-1))
            if v>=.5:free.remove(j);mat[i,i]+=1
            else:extra.append((p,i))
        for p,i in extra:
            v,j=max(((iou(p['box'],gt[j]['box']),j) for j in free),default=(0,-1))
            if v>=.5:free.remove(j);mat[LABELS.index(gt[j]['label']),i]+=1
            else:mat[5,i]+=1
        for j in free:mat[LABELS.index(gt[j]['label']),5]+=1
    t,f,m=[sum(r[j] for r in rows) for j in (1,2,3)]
    check(t==int(mat.trace()) and t+m==618,'Matching check failed')
    rows.append(['Overall',t,f,m,t/max(1,t+f),t/(t+m),2*t/(2*t+f+m),sum(r[-2] for r in rows)/5,sum(r[-1] for r in rows)/5])
    return rows,mat
def gallery(data,dest):
    with dest.open('w',encoding='utf8') as f:
        f.write("""<!doctype html><meta charset=utf-8><title>LensRoad | Head640</title><style>body{font:16px system-ui;background:#11212c;color:white;margin:3%}article{display:flex;gap:1%}div{width:32%}svg{width:100%}section{border-top:1px solid #547580;padding:16px 0}button{padding:8px}nav{position:sticky;top:0;background:#11212c;padding:10px;z-index:1}</style><h2>RetinaNet / Head640 · Test</h2><nav><button onclick="move(-1)">Previous</button> <span id="num"></span> <button onclick="move(1)">Next</button>   Score ≥ 25% · Boxes numbered in list order</nav>""")
        for k,r in data.items():
            im=photo(r);w,h=im.size;buf=io.BytesIO();im.save(buf,'JPEG',quality=85)
            src=base64.b64encode(buf.getvalue()).decode()
            f.write(f'<section hidden>Image {k}<article>')
            for name,group,col in [('Original',[],'white'),('Ground truth',r['gt'],'cyan'),('RetinaNet',[p for p in r['pred'] if p['score']>=.25],'orange')]:
                f.write(f'<div><h3 style="color:{col}">{name}</h3><svg viewBox="0 0 {w} {h}"><image width="{w}" height="{h}" href="data:image/jpeg;base64,{src}"/>')
                labels=[]
                for j,b in enumerate(group,1):
                    x,y,X,Y=b['box']
                    f.write(f'<rect x="{x}" y="{y}" width="{X-x}" height="{Y-y}" fill="none" stroke="{col}" stroke-width="4"/><text x="{x+3}" y="{y+24}" font-size="23" fill="{col}" stroke="black" stroke-width="1">{j}</text>')
                    labels.append(escape(b['label'] if 'label' in b else b['retina']+' '+format(b['score'],'.1%')))
                f.write('</svg><ol>'+''.join('<li>'+s+'</li>' for s in labels)+'</ol></div>')
            f.write('</article></section>')
        f.write('<script>const pages=document.querySelectorAll("section");let i=0;function move(d){pages[i].hidden=true;i=(i+d+pages.length)%pages.length;pages[i].hidden=false;document.getElementById("num").textContent=(i+1)+" / "+pages.length}move(0)</script>')
def find(name):
    for d in [ROOT,ROOT.parent,Path.home()/'Downloads',*ROOT.parent.glob('LensRoad_Backup_*')]:
        if (d/name).is_file():return d/name
    raise FileNotFoundError('Place '+name+' in '+str(ROOT))
def main():
    with zipfile.ZipFile(find('LensRoad_Head640.zip')) as z:w=z.read('selected.pth')
    check(hashlib.sha256(w).hexdigest()==DIGEST,'Wrong checkpoint')
    with zipfile.ZipFile(find('LensRoad_V2_test_fvtlf3ad.zip')) as z:data=json.loads(z.read('regions.json'))
    check(len(data)==316 and sum(len(r['gt']) for r in data.values())==618,'Wrong test set')
    for k,r in data.items():
        p=(SOURCE/r['file']).resolve()
        check(k.isdigit() and r['split']=='test' and p.is_relative_to(SOURCE.resolve()) and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha'],'Check '+str(p))
        del r['pred']
    print('Verified Head640 and 316 test photos. Starting CPU inference.',flush=True)
    cache=ROOT.parent/('Head640_cache_'+DIGEST[:10]+'_'+hashlib.sha256(json.dumps(data).encode()).hexdigest()[:10])
    cache.mkdir(exist_ok=True)
    worker(dict(items=data,w=w,cache=cache))
    for k,r in data.items():r['pred']=json.loads((cache/(k+'.json')).read_text())
    rows,mat=measure(data)
    out=Path(tempfile.mkdtemp(dir=ROOT.parent,prefix='Head640_Test_'))
    table(out/'metrics.csv',[['class','TP','FP','FN','precision','recall','F1','AP50','AP50_95']]+rows)
    labs=LABELS+['Background']
    table(out/'confusion.csv',[['actual / predicted']+labs]+[[l]+v for l,v in zip(labs,mat.tolist())])
    dump(out/'regions.json',data)
    for key,v in zip(['Precision','Recall','F1','mAP50','mAP50-95'],rows[-1][4:]):print(key,format(v,'.2%'))
    print('Results ZIP:',shutil.make_archive(str(out),'zip',out),flush=True)
    page=out/'review.html'
    gallery(data,page)
    print('Gallery:',page)
    webbrowser.open(page.as_uri())
if __name__=='__main__':main()
