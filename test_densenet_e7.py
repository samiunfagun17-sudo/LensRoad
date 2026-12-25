"""LensRoad: evaluate the selected fixed ROI classifier. No fitting or downloads."""
import hashlib, csv, os, json, tempfile, zipfile, shutil, sys
from collections import Counter
from pathlib import Path
from datetime import datetime
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','2')
names=['Cracks','Damaged_Asphalt','Open_Manhole','Potholes','Water_Filled_Potholes']
def check(ok,msg):
    if not ok: raise ValueError(msg)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerows(rows)
def metrics(m):
    scores=[]
    for i,row in enumerate(m):
        t=row[i]; n=sum(row); pred=sum(r[i] for r in m)
        scores.append([names[i],t/max(1,pred),t/max(1,n),2*t/max(1,n+pred),n])
    overall={'accuracy':sum(r[i] for i,r in enumerate(m))/sum(map(sum,m))}
    for k,key in enumerate(['precision','recall','f1'],1):
        overall['macro_'+key]=sum(row[k] for row in scores)/len(scores)
    return overall,scores
def select(rows):
    scenes={}; seen=set(); test=[]
    for r in rows:
        s=r['split']
        check(s in ('train','val','test') and scenes.setdefault(r['scene_id'],s)==s,'Invalid split or shared scene')
        check(r['annotation_id'] not in seen,'Duplicate annotation')
        seen.add(r['annotation_id'])
        if s=='test':
            check(r['label']==names[int(r['class_id'])],'Label mismatch')
            test.append(r)
    check(len({r['image_id'] for r in test})==316 and Counter(r['label'] for r in test)==dict(zip(names,[182,188,12,144,92])),'Unexpected test split. Check quality_v1.')
    return test
def main():
    root=Path(__file__).resolve().parent
    roi=root/'roi_experiment'
    rows=read(roi/'quality_v1'/'objects_deduplicated.csv')
    test=select(rows)
    ids=sorted((r['image_id'],r['annotation_id'],r['scene_id'],r['label']) for r in test)
    check(hashlib.sha256(json.dumps(ids).encode()).hexdigest()=='8d4b00e15358a2be078e38c94eb9f027f37607477fa10f36822380b23cf57ae9','Test IDs differ from original run')
    files=[roi/'prepared_v2'/r['crop'] for r in test]
    for f in files:check(f.is_file(),f'Missing crop: {f}')
    paths=[d/'DenseNet_Continue.zip' for d in [root,root.parent,Path.home()/'Downloads',Path.home()/'Desktop']]
    zpath=Path(sys.argv[1]) if len(sys.argv)>1 else next((p for p in paths if p.is_file()),None)
    check(zpath and zpath.is_file(),'Copy DenseNet_Continue.zip beside this script or pass its full path.')
    print('Test split verified: 316 images / 618 annotated objects',flush=True)
    print('Results archive:',zpath,flush=True)
    import numpy as np
    from PIL import Image
    import tensorflow as tf
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    with zipfile.ZipFile(zpath) as z,tempfile.TemporaryDirectory() as tmp:
        state=json.loads(z.read('state.json'))
        check(state['best_epoch']==7 and state['trial']=='fixed_continue_v1','Wrong training run')
        p=Path(tmp)/'best.keras'
        p.write_bytes(z.read('best.keras'))
        check(hashlib.sha256(p.read_bytes()).hexdigest()=='dbc70e6ba7f0fb8a210016ebf9057c090328fc1637b72ff7a4cb6743b9d032f5','Different checkpoint')
        print('Verified best.keras | additional epoch 7',flush=True)
        net=tf.keras.models.load_model(p,compile=False)
    check(net.output_shape[-1]==5 and tuple(net.input_shape[1:])==(224,224,3),'Unexpected model dimensions')
    matrix=[[0]*5 for _ in names]; results=[['image_id','annotation_id','scene_id','truth','prediction','confidence']]
    for start in range(0,len(test),8):
        batch=[]
        for f in files[start:start+8]:
            with Image.open(f) as im:
                check(im.size==(224,224),f'Unexpected crop size: {f}')
                batch.append(np.asarray(im.convert('L').convert('RGB'),dtype=np.float32))
        x=tf.keras.applications.densenet.preprocess_input(np.stack(batch))
        probs=net(x,training=False).numpy()
        check(np.isfinite(probs).all(),'Nonfinite model output')
        for r,v in zip(test[start:start+8],probs):
            i=int(r['class_id']);j=int(v.argmax());matrix[i][j]+=1
            results.append([r['image_id'],r['annotation_id'],r['scene_id'],names[i],names[j],float(v[j])])
        if len(results)-1 in (80,160,240,320,400,480,560,618):print(len(results)-1,'/ 618',flush=True)
    summary,scores=metrics(matrix)
    dest=root.parent/('DenseNet_E7_Test_'+datetime.now().strftime('%Y%m%d_%H%M%S'))
    dest.mkdir()
    write(dest/'report.csv',[['class','precision','recall','f1','support']]+scores)
    write(dest/'confusion.csv',[['actual / predicted']+names]+[[n]+r for n,r in zip(names,matrix)])
    write(dest/'predictions.csv',results)
    (dest/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print('FINAL TEST RESULTS | fixed ground-truth ROIs')
    baseline={'accuracy': 0.6051779935275081, 'macro_precision': 0.6597675486652821, 'macro_recall': 0.6598749462070461, 'macro_f1': 0.6582213059315964}
    write(dest/'comparison.csv',[['metric','original','epoch7','change_pp']]+[[k,baseline[k],v,100*(v-baseline[k])] for k,v in summary.items()])
    for key,v in summary.items():print(key,format(v,'.2%'), 'change',format(100*(v-baseline[key]),'+.2f'),'pp')
    print('Correct:',sum(matrix[i][i] for i in range(5)),'/ 618')
    print('Saved:',shutil.make_archive(str(dest),'zip',dest))
if __name__=='__main__':main()
