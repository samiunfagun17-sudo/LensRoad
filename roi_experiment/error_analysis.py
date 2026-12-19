"""Inference-only audit. Run from any directory; creates a fresh output directory."""
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import confusion_matrix, classification_report
from tensorflow import keras
from data import HERE, DATA, SOURCE, dataset
from model import CLASS_NAMES as labels

FINAL = HERE / 'resumed_roi_v1' / 'final'
short = ['Crack', 'Asphalt', 'Manhole', 'Pothole', 'Water-filled']


def gallery(rows, output):
    if rows.empty:
        return
    panel = Image.new('RGB', (960, 212 * len(rows)), '#f4f5f7')
    font = ImageFont.load_default(size=16)
    for i, r in enumerate(rows.itertuples()):
        y = i * 212
        with Image.open(SOURCE / r.filename) as im, Image.open(DATA / r.crop) as crop:
            im = im.convert('RGB')
            x, top, w, h = json.loads(r.bbox)
            ImageDraw.Draw(im).rectangle((x, top, x+w, top+h), outline='#ffac28', width=6)
            panel.paste(im.resize((200, 200)), (6, y+6))
            panel.paste(crop.resize((200, 200)), (212, y+6))
        text = (f'COCO: {short[r.class_id]}    Prediction: {short[r.pred]} ({r.confidence:.1%})\n'
                f'Annotation {r.annotation_id}   /   image {r.image_id}   /   scene {r.scene_id}\n'
                f'Box: {w:.0f} x {h:.0f} px    Letterbox padding: {r.padding:.0%}\n'
                'Left: annotated scene     Right: classifier crop')
        ImageDraw.Draw(panel).multiline_text((432, y+48), text, font=font, fill='#16263a', spacing=10)
    panel.save(output, quality=92)


def analyze(name, manifest, out):
    folder = FINAL / name
    frame = pd.read_csv(HERE / 'quality_v1' / manifest)
    history = pd.read_csv(folder / 'training_log.csv')
    best = json.loads((folder / 'training_summary.json').read_text())['best_epoch']
    print(name, 'selected', best, history[['epoch','accuracy','val_accuracy','loss','val_loss','macro_f1']].round(4).to_string(index=False))
    model = keras.models.load_model(folder / 'best.keras', compile=False)
    counts = frame.query("split=='train'").label.value_counts()
    for split in ('val','test'):
        d = frame[frame.split == split].copy().reset_index(drop=True)
        prefix = out / (name + '_' + split)
        def file(suffix):
            return prefix.with_name(prefix.name + '_' + suffix)
        scores = model.predict(dataset(d,'roi'), verbose=0)
        d['pred'] = scores.argmax(1)
        d['prediction'] = d.pred.map(dict(enumerate(labels)))
        d['confidence'] = scores.max(1)
        d['wrong'] = d.pred != d.class_id
        d['high'] = d.confidence >= .90
        d['high_error'] = d.high & d.wrong
        d['small'] = d.bbox_fraction < .01
        bounds = np.array(d.crop_bounds.map(json.loads).tolist())
        sides = bounds[:,2:] - bounds[:,:2]
        d['padding'] = 1 - np.rint(224*sides.min(1)/sides.max(1))/224
        d['heavy'] = d.padding >= .5
        d['mixed'] = d.image_id.isin(mixed)
        d['swap'] = ((d.pred==1)&(d.class_id==3)) | ((d.pred==3)&(d.class_id==1))
        cm = confusion_matrix(d.class_id,d.pred,labels=range(5))
        saved = pd.read_csv(folder / f'{split}_confusion_matrix.csv', index_col=0)
        np.testing.assert_array_equal(cm,saved.loc[labels,labels].values)
        stats = pd.DataFrame(classification_report(d.class_id,d.pred,target_names=labels,output_dict=True,zero_division=0)).T.loc[labels]
        stats['errors'] = cm.sum(1)-cm.diagonal()
        stats['error_share'] = stats.errors/d.wrong.sum()
        stats['one_vs_rest_accuracy'] = 1-(cm.sum(0)+cm.sum(1)-2*cm.diagonal())/len(d)
        stats['training_count'] = counts
        stats.to_csv(file('class_metrics.csv'))
        d[labels] = scores
        d.to_csv(file('predictions.csv'),index=False)
        print(split, 'correct', (~d.wrong).sum(), 'high',d.high.sum(),'wrong high', d.high_error.sum(),
              'high swaps', (d.high & d.swap).sum(), 'scenes',d.scene_id.nunique())
        if split=='test':
            print(stats.round(3).to_string())
        errors = d[d.wrong].sort_values('confidence',ascending=False)
        print(errors[['annotation_id','class_id','pred','confidence']].head(3).to_string(index=False))
        gallery(errors.drop_duplicates('scene_id').head(6), file('errors.jpg'))
        gallery(errors[errors.swap].groupby('class_id').head(12).drop_duplicates('scene_id').groupby('class_id').head(3),file('swaps.jpg'))
        if split=='val':
            tables=[]
            for flag in ('small','heavy','mixed'):
                for label, part in [('All',d),*d.groupby('label')]:
                    for value, group in part.groupby(flag):
                        tables.append([flag,label,value,len(group),group.scene_id.nunique(),group.wrong.sum(),round(group.wrong.mean(),3)])
            table=pd.DataFrame(tables,columns=['flag','class','present','n','scenes','errors','error_rate'])
            table.to_csv(file('factors.csv'),index=False)
            print(table.to_string(index=False))
    keras.backend.clear_session()


if __name__ == '__main__':
    out=HERE / datetime.now().strftime('error_analysis_%Y%m%d_%H%M%S')
    out.mkdir(exist_ok=False)
    print(out,flush=True)
    images=pd.read_csv(HERE/'quality_v1'/'images_deduplicated.csv')
    mixed=set(images[images.labels.str.contains('|',regex=False)].image_id)
    analyze('paired_roi','paired_single_label.csv',out)
    analyze('all_roi','objects_deduplicated.csv',out)
