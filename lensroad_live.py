"""Local single-image demonstration. Run py -3.12 lensroad_live.py 449 from LensRoad."""
import sys, os, csv, io, json, base64, hashlib, tempfile, subprocess, webbrowser, zipfile
from pathlib import Path
from html import escape
from PIL import Image

ROOT = Path.cwd() if Path('roi_experiment/quality_v1').is_dir() else Path(__file__).resolve().parent
ROI = ROOT / 'roi_experiment'
SOURCE = ROOT / 'results/_dataset/Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation/train'
LABELS = ['Cracks','Damaged_Asphalt','Open_Manhole','Potholes','Water_Filled_Potholes']
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')

def weights(detector):
    if detector:
        name,entry,digest = 'LensRoad_Head640.zip','selected.pth','60a3f54d9a18600ab6002165fbbea019260c05ce04f3f8148e01ba7229de0165'
    else:
        name,entry,digest = 'DenseNet_Continue.zip','best.keras','dbc70e6ba7f0fb8a210016ebf9057c090328fc1637b72ff7a4cb6743b9d032f5'
    with zipfile.ZipFile(ROOT/name) as archive:
        raw=archive.read(entry)
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('Unexpected model: '+name)
    return raw

def detect(photo, dest):
    import torch
    from torchvision.models.detection import retinanet_resnet50_fpn_v2
    from torchvision.transforms.functional import to_tensor
    torch.set_num_threads(2)
    ck=torch.load(io.BytesIO(weights(True)),map_location='cpu',weights_only=True)
    if list(ck['classes'])!=LABELS or ck['extra']!=5:raise ValueError('Checkpoint mismatch')
    model=retinanet_resnet50_fpn_v2(weights=None,weights_backbone=None,num_classes=6,
        min_size=640,max_size=1024,score_thresh=.001,detections_per_img=100)
    model.load_state_dict(ck['weights'])
    model.eval()
    with Image.open(photo) as im,torch.inference_mode():
        result=model([to_tensor(im.convert('RGB'))])[0]
    boxes=[(LABELS[k-1],s,b) for k,s,b in zip(result['labels'].tolist(),result['scores'].tolist(),
        result['boxes'].tolist()) if 1<=k<=5 and s>=.25 and b[2]>b[0] and b[3]>b[1]]
    dest.write_text(json.dumps(boxes))

def classify(crops,tmp):
    import tensorflow as tf
    import numpy as np
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    p=tmp/'best.keras'
    p.write_bytes(weights(False))
    net=tf.keras.models.load_model(p,compile=False)
    x=np.stack([np.asarray(c.convert('L').convert('RGB'),dtype=np.float32) for c in crops])
    pred=net(tf.keras.applications.densenet.preprocess_input(x),training=False).numpy()
    return [(LABELS[int(v.argmax())],float(v.max())) for v in pred]

def encoded(im):
    buf=io.BytesIO()
    im.save(buf,'PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()

def render(k,photo,gt,boxes,crops,labels):
    w,h=photo.size
    url=encoded(photo)
    def panel(title,regions,color):
        s=f'<article><h3>{title}</h3><svg viewBox="0 0 {w} {h}"><image href="{url}" width="{w}" height="{h}"/>'
        lines=[]
        for i,(name,score,(x,y,X,Y)) in enumerate(regions,1):
            s+=f'<rect x="{x}" y="{y}" width="{X-x}" height="{Y-y}" fill="none" stroke="{color}" stroke-width="4"/><text x="{min(w-30,x+2)}" y="{min(h-3,y+24)}" fill="{color}" stroke="black" stroke-width="1" font-weight="bold" font-size="24">{i}</text>'
            lines.append('<li>'+escape(name.replace('_',' '))+('' if score is None else f' · {score:.1%}')+'</li>')
        return s+'</svg><ol>'+''.join(lines)+'</ol>'+('No detections at 25%.' if not regions and title.startswith('Retina') else '')+'</article>'
    s="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LensRoad · Single-image review</title><style>
body{margin:3%;font:16px/1.5 system-ui;color:#edf7fb;background:#0b1924}main{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
h3{margin:0 0 10px}article{background:#152b39;padding:16px;border-radius:14px}svg{width:100%}p{color:#bdcfde}b{color:#67e9cf}section{display:flex;flex-wrap:wrap;gap:14px}img{width:145px;display:block;margin:8px 0}@media(max-width:800px){main{grid-template-columns:1fr}}</style>"""
    s+=f'<h1>LensRoad / Test image {escape(k)}</h1><p>Head640 · Full-image detection · Score ≥ 25% · Scores are model confidence, not accuracy.</p><main>'
    s+=panel('Original',[],None)+panel('Ground truth',gt,'#69f3db')+panel('RetinaNet prediction',boxes,'#ffd172')
    s+='</main><h2>DenseNet121 / Annotated crops</h2><p>Each crop comes from a dataset annotation. These classifications are independent of the RetinaNet predictions.</p><section>'
    for i,(crop,(name,score)) in enumerate(zip(crops,labels)):
        s+=f'<article>Crop {i+1}<img src="{encoded(crop)}">Actual · {escape(gt[i][0].replace("_"," "))}<br>Predicted · <b>{name.replace("_"," ")} {score:.1%}</b></article>'
    return s+'</section></html>'

def load_rows(name):
    with (ROI/'quality_v1'/name).open(encoding='utf-8-sig',newline='') as f:
        return [r for r in csv.DictReader(f) if r['split']=='test']

def main():
    test={r['image_id']:r for r in load_rows('images_deduplicated.csv')}
    if len(test)!=316:raise ValueError('Expected 316 test images')
    k=sys.argv[1] if len(sys.argv)>1 else '449'
    if k=='--list':
        print('Test image IDs:',', '.join(sorted(test,key=int)));return
    if k not in test:raise SystemExit('Use a test image ID. List IDs with --list')
    photo=SOURCE/test[k]['filename']
    if hashlib.sha256(photo.read_bytes()).hexdigest()!=test[k]['sha256']:raise ValueError('Photo mismatch')
    rows=[r for r in load_rows('objects_deduplicated.csv') if r['image_id']==k]
    gt=[];crops=[]
    for r in rows:
        x,y,w,h=json.loads(r['bbox'])
        gt.append((r['label'],None,(x,y,x+w,y+h)))
        with Image.open(ROI/'prepared_v2'/r['crop']) as c:
            if c.size!=(224,224):raise ValueError('Unexpected crop size')
            crops.append(c.convert('L'))
    with tempfile.TemporaryDirectory() as d:
        tmp=Path(d)
        print('1/2 RetinaNet | image',k,flush=True)
        subprocess.run([str(ROOT/'.venv-retinanet/Scripts/python.exe'),str(Path(__file__).resolve()),'--detect',str(photo),str(tmp/'boxes.json')],check=True)
        boxes=json.loads((tmp/'boxes.json').read_text())
        print('2/2 DenseNet121 | annotated crops:',len(crops),flush=True)
        labels=classify(crops,tmp)
    dest=Path(tempfile.mkdtemp(prefix='LensRoad_Live_',dir=ROOT.parent))/'review.html'
    with Image.open(photo) as im:
        dest.write_text(render(k,im.convert('RGB'),gt,boxes,crops,labels),encoding='utf8')
    print('Saved:',dest)
    webbrowser.open(dest.as_uri())

if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--detect':detect(Path(sys.argv[2]),Path(sys.argv[3]))
    else:main()
