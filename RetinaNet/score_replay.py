"""Score cached detections using Kaggle's COCO bbox settings. No model execution."""
from collections import Counter
from zipfile import ZipFile
import csv
import io
import json
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from replay import OUT, HERE, ARCHIVE, CLASSES, require


def wh(box):
    b=np.asarray(box,dtype=np.float32)
    b[2:]-=b[:2]
    return b.tolist()


def iou(a,b):
    w,h=[max(0,min(a[i+2],b[i+2])-max(a[i],b[i])) for i in range(2)]
    def area(x):
        return (x[2]-x[0])*(x[3]-x[1])
    return w*h/(area(a)+area(b)-w*h)


def save(file,rows):
    with file.open('x',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def gallery(rows,examples,archive):
    # Highest-confidence error per distinct scene. Green = annotation, red = detector.
    selected=[]
    used=set()
    for r in sorted(rows,key=lambda x:-x['score']):
        if r['scene_id'] not in used:
            selected.append(r)
            used.add(r['scene_id'])
        if len(selected)==8:
            break
    canvas=Image.new('RGB',(1000,4*570),'#112231')
    font=ImageFont.load_default(size=16)
    with ZipFile(archive) as z:
        for index,r in enumerate(selected):
            i=r['image_id']
            image=Image.open(io.BytesIO(z.read(f'images/test/{i}.jpg'))).convert('RGB')
            draw=ImageDraw.Draw(image)
            for obj in examples[i]['gt']:
                draw.rectangle(obj['xyxy'],outline='#26fe96',width=4)
            draw.rectangle(r['xyxy'],outline='#ff5252',width=3)
            x,y=500*(index%2),570*(index//2)
            canvas.paste(image.resize((498,498)),(x,y))
            d=ImageDraw.Draw(canvas)
            d.text((x+10,y+507),f"#{i}   {r['predicted']} {r['score']:.1%}   |   {r['type']}",font=font)
            d.text((x+10,y+533),f"Nearest label: {r['nearest']}   IoU {r['iou']:.3f}",font=font,fill='#75efbf')
    with (OUT/'false_positives.jpg').open('xb') as f:
        canvas.save(f,format='JPEG',quality=92)


def report(summary,by_class):
    lines = [
        '# RetinaNet | Test-set replay',
        '',
        'Epoch 12 selected on validation box mAP50–95. No test-based tuning. '
        'The Kaggle JSON contains aggregate metrics only. Class scores and error types below come from local CPU inference.',
        '',
        '![Training and validation](curves/overview.png)',
        '',
        '| Metric | Kaggle | Replay | Difference (percentage points) |',
        '|---|---:|---:|---:|',
    ]
    for key,value in summary['local'].items():
        lines.append(f"| {key} | {summary['kaggle'][key]:.5%} | {value:.5%} | {summary['delta'][key]*100:+.6f} |")
    lines += [
        '',
        'AP: COCO boxes at 0.50 and mean over 0.50:0.05:0.95, all sizes. '
        'Precision and recall: class-aware one-to-one matching at score ≥0.25, IoU ≥0.50.',
        '',
        '| Class | Objects | AP50 | AP50–95 | Precision | Recall | TP | FP | FN |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for r in by_class:
        lines.append('| {label} | {support} | {ap50:.2%} | {ap50_95:.2%} | {precision:.2%} | '
                     '{recall:.2%} | {tp} | {fp} | {fn} |'.format(**r))
    lines += ['', '## False positives', '',
              '{fp} unmatched detections across {fp_images} test images; {high_fp} scored at least 90%. '
              'There were {tp} matched objects and {fn} missed objects.'.format(**summary),
              '', 'These are diagnostic overlap bins, not confirmed causes. A detection overlapping an already '
              'matched same-class object by ≥0.50 is counted as a duplicate first. Otherwise the best overlap '
              'determines its bin: ≥0.50 different class; 0.10–<0.50 partial; <0.10 low. Low overlap can include '
              'unlabeled damage. Images with no damage are absent, so a healthy-road false-alarm rate is unavailable.',
              '']
    for name,count in summary['fp_types'].most_common():
        lines.append(f"- {name}: {count} ({count/summary['fp']:.1%})")
    lines += ['', 'Wrong-class pairs (nearest annotation → prediction, detections not unique objects):', '']
    for pair,count in summary['wrong_classes'].most_common():
        lines.append(f'- {pair}: {count}')
    lines += ['', 'Red: unmatched prediction. Green: annotation. Top scores from eight different scenes.',
              '', '![False positives](false_positives.jpg)', '',
              '[Errors](false_positives.csv) · [Class metrics](by_class.csv) · [Test membership](test_manifest.csv)']
    with (OUT/'REPORT.md').open('x',encoding='utf8') as f:
        f.write('\n'.join(lines)+'\n')


def main(archive):
    examples={}
    for p in sorted((OUT/'predictions').glob('*.json')):
        r=json.loads(p.read_text())
        require(r['image']['image_id']==p.stem and r['image']['split']=='test',p)
        examples[p.stem]=r
    require(len(examples)==316,'Complete the 316-image replay first')
    images,anns,dt=[],[],[]
    for idx,(key,r) in enumerate(examples.items()):
        images.append(dict(id=idx,width=640,height=640))
        for a in r['gt']:
            box=wh(a['xyxy'])
            anns.append(dict(id=len(anns)+1,image_id=idx,category_id=CLASSES.index(a['label'])+1,
                             bbox=box,area=box[2]*box[3],iscrowd=0))
        for a in r['pred']:
            dt.append(dict(image_id=idx,category_id=CLASSES.index(a['label'])+1,bbox=wh(a['xyxy']),
                           score=a['confidence'],xyxy=a['xyxy']))
    require(len(anns)==618,'test annotations')
    gt=COCO()
    gt.dataset=dict(info={},images=images,annotations=anns,
                    categories=[dict(id=k+1,name=n) for k,n in enumerate(CLASSES)])
    gt.createIndex()
    detections=gt.loadRes(dt)
    ev=COCOeval(gt,detections,'bbox')
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    tp,fp,support=Counter(),Counter(),Counter(x['category_id'] for x in anns)
    errors=[]
    ids=list(examples)
    for e in ev.evalImgs:
        if e is None or e['aRng']!=ev.params.areaRng[0]:
            continue
        k=e['category_id']
        for score,match,did in zip(e['dtScores'],e['dtMatches'][0],e['dtIds']):
            if score<.25:
                continue
            if match:
                tp[k]+=1
                continue
            fp[k]+=1
            i=ids[e['image_id']]
            r=examples[i]
            box=detections.anns[did]['xyxy']
            overlaps=[(iou(box,x['xyxy']),x['label']) for x in r['gt']]
            overlap,nearest=max(overlaps)
            label=CLASSES[k-1]
            if any(j>=.5 and name==label for j,name in overlaps):
                kind='duplicate'
            elif overlap>=.5:
                kind='wrong class'
            elif overlap>=.1:
                kind='partial overlap'
            else:
                kind='low overlap'
            errors.append(dict(image_id=i,scene_id=r['image']['scene_id'],predicted=label,
                               score=score,type=kind,nearest=nearest,iou=overlap,xyxy=box))
    by_class=[]
    for k,name in enumerate(CLASSES,1):
        p=ev.eval['precision'][:,:,k-1,0,-1]
        by_class.append(dict(label=name,support=support[k],tp=tp[k],fp=fp[k],fn=support[k]-tp[k],
            precision=tp[k]/max(1,tp[k]+fp[k]),recall=tp[k]/support[k],
            ap50=float(p[0][p[0]>=0].mean()),ap50_95=float(p[p>=0].mean())))
    hits=sum(tp.values())
    metrics=dict(map50=float(ev.stats[1]),map50_95=float(ev.stats[0]),
                 precision=hits/(hits+len(errors)),recall=hits/len(anns))
    test=json.loads((HERE/'test.json').read_text())
    summary=dict(local=metrics,kaggle=test,delta={k:v-test[k] for k,v in metrics.items()},
        tp=hits,fp=len(errors),fn=len(anns)-hits,fp_images=len({r['image_id'] for r in errors}),
        fp_types=Counter(r['type'] for r in errors),
        wrong_classes=Counter(r['nearest']+' -> '+r['predicted'] for r in errors if r['type']=='wrong class'),
        high_fp=sum(r['score']>=.9 for r in errors))
    print(json.dumps(summary,indent=2))
    for r in by_class:
        print(r)
    save(OUT/'by_class.csv',by_class)
    save(OUT/'false_positives.csv',sorted(errors,key=lambda x:-x['score']))
    save(OUT/'test_manifest.csv',[r['image'] for r in examples.values()])
    gallery(errors,examples,archive)
    report(summary,by_class)
    with (OUT/'replay_summary.json').open('x') as f:
        json.dump(summary,f,indent=2)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,default=ARCHIVE)
    main(parser.parse_args().archive)
