"""Score validation only, reusing the replay's COCO matching and box arithmetic."""
import json
from collections import Counter
from itertools import combinations
from audit_inference import OUT, CLASSES, require, save
from score_replay import COCO, COCOeval, wh, iou, save as table


def main():
    data=[]
    images=[]; anns=[]; dt=[]
    for idx,path in enumerate(sorted((OUT/'val').glob('*.json'))):
        r=json.loads(path.read_text())
        require(r['image']['split']=='val' and path.stem==r['image']['image_id'],path)
        data.append(r)
        images.append(dict(id=idx,width=640,height=640))
        for a in r['gt']:
            b=wh(a['xyxy'])
            anns.append(dict(id=len(anns)+1,image_id=idx,category_id=CLASSES.index(a['label'])+1,
                             bbox=b,area=b[2]*b[3],iscrowd=0))
        for a in r['pred']:
            dt.append(dict(image_id=idx,category_id=CLASSES.index(a['label'])+1,bbox=wh(a['xyxy']),
                           score=a['confidence'],xyxy=a['xyxy']))
    require(len(data)==316 and len(anns)==620,'Incomplete validation')
    gt=COCO()
    gt.dataset=dict(info={},images=images,annotations=anns,
                    categories=[dict(id=k+1,name=n) for k,n in enumerate(CLASSES)])
    gt.createIndex()
    detections=gt.loadRes(dt)
    ev=COCOeval(gt,detections,'bbox')
    ev.evaluate(); ev.accumulate(); ev.summarize()
    support=Counter(a['label'] for r in data for a in r['gt'])
    rows=[]
    for e in ev.evalImgs:
        if not e or e['aRng']!=ev.params.areaRng[0]:continue
        r=data[e['image_id']]
        label=CLASSES[e['category_id']-1]
        for score,match,did in zip(e['dtScores'],e['dtMatches'][0],e['dtIds']):
            if score<.1:continue
            box=detections.anns[did]['xyxy']
            overlaps=[(iou(box,x['xyxy']),x['label']) for x in r['gt']]
            overlap,nearest=max(overlaps)
            kind=('TP' if match else 'duplicate' if any(j>=.5 and n==label for j,n in overlaps)
                  else 'wrong class' if overlap>=.5 else 'partial' if overlap>=.1 else 'low')
            rows.append(dict(image=r['image']['image_id'],scene=r['image']['scene_id'],label=label,
                          score=score,type=kind,nearest=nearest,iou=overlap,area=wh(box)[2]*wh(box)[3]/640**2,box=box))
    table(OUT/'matches.csv',rows)
    def metrics(label,threshold,subset,n):
        tp=sum(a['type']=='TP' for a in subset)
        return dict(label=label,threshold=threshold,tp=tp,fp=len(subset)-tp,fn=n-tp,
                    precision=tp/max(1,len(subset)),recall=tp/n,f1=2*tp/(len(subset)+n))
    sweep=[]; best={}
    for label in CLASSES+['micro']:
        subset=[a for a in rows if label=='micro' or a['label']==label]
        scores=[metrics(label,t/100,[a for a in subset if a['score']>=t/100],support.get(label,620)) for t in range(10,91)]
        sweep.extend(scores)
        best[label]=max(scores,key=lambda x:(x['f1'],x['threshold']))
        print(scores[15],best[label])
    table(OUT/'sweep.csv',sweep)
    chosen=metrics('combined','per class',[a for a in rows if a['score']>=best[a['label']]['threshold']],620)
    base=[a for a in rows if a['score']>=.25]
    pairs=[]
    for i in {a['image'] for a in base}:
        for a,b in combinations([x for x in base if x['image']==i],2):
            j=iou(a['box'],b['box'])
            if j>=.5:pairs.append(dict(image=i,a=a['label'],b=b['label'],iou=j,correct=(a['type']=='TP')+(b['type']=='TP')))
    if pairs:table(OUT/'overlaps.csv',sorted(pairs,key=lambda p:-p['iou']))
    summary=dict(map50=ev.stats[1],map50_95=ev.stats[0],best=best,combined=chosen,
        types=Counter(x['type'] for x in base),high_fp=sum(x['type']!='TP' and x['score']>=.9 for x in base),
        overlap_images=len({p['image'] for p in pairs}),paired=Counter(p['correct'] for p in pairs),
        overlaps=Counter(p['a']+' / '+p['b'] for p in pairs),
        manhole=Counter(x['type']+(' large' if x['area']>=.25 else ' smaller') for x in base if x['label']=='Open_Manhole'))
    save(OUT/'validation.json',summary)
    print(summary)


if __name__=='__main__':
    main()
