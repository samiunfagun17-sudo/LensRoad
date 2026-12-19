"""Create an independent, non-destructive ROI quality audit and paired manifests."""
import collections
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).resolve().parent
PREP = HERE / 'prepared_v2'
SOURCE = HERE.parent / 'results' / '_dataset' / 'Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation' / 'train'
OUT = HERE / 'quality_v1'
NAMES = ['Cracks', 'Damaged_Asphalt', 'Open_Manhole', 'Potholes', 'Water_Filled_Potholes']


def signature(frame):
    return sorted((r.label, tuple(json.loads(r.bbox))) for r in frame.itertuples())


def main():
    if OUT.exists(): raise FileExistsError(f'Refusing to overwrite {OUT}')
    coco=json.loads((SOURCE/'_annotations.coco.json').read_text(encoding='utf8'))
    anns={a['id']:a for a in coco['annotations']}; cats={c['id']:c['name'] for c in coco['categories']}
    images=pd.read_csv(PREP/'images.csv'); objects=pd.read_csv(PREP/'objects.csv')
    candidates=pd.read_csv(PREP/'review_elongated_boxes.csv')
    issues=[]
    # Resolve byte-identical images only if their object labels and boxes agree.
    remove=[]; duplicates=[]
    for digest, group in images.groupby('sha256'):
        if len(group)<2: continue
        group=group.sort_values('image_id'); keep=int(group.iloc[0].image_id)
        expected=signature(objects[objects.image_id==keep])
        for row in group.iloc[1:].itertuples():
            same=signature(objects[objects.image_id==row.image_id])==expected
            duplicates.append({'sha256':digest,'keep_image_id':keep,'duplicate_image_id':int(row.image_id),'split':row.split,'annotations_match':same})
            if not same: raise ValueError(f'Duplicate image {row.image_id} has differing annotations; resolve manually.')
            remove.append(int(row.image_id))
    unique_images=images[~images.image_id.isin(remove)].copy()
    unique_objects=objects[~objects.image_id.isin(remove)].copy()
    # Read every image and crop; check labels, dimensions, split, and pixel-for-pixel crop recreation.
    image_by_id=images.set_index('image_id'); coco_ids={x['id']:x for x in coco['images']}
    for row in images.itertuples():
        try:
            path=SOURCE/row.filename
            if hashlib.sha256(path.read_bytes()).hexdigest()!=row.sha256: issues.append(('image_hash',row.image_id))
            with Image.open(path) as im:
                im.load()
                if im.size!=(coco_ids[row.image_id]['width'],coco_ids[row.image_id]['height']): issues.append(('image_dimensions',row.image_id))
        except Exception as e: issues.append(('image_unreadable',f'{row.image_id}: {e}'))
    for row in objects.itertuples():
        try:
            ann=anns[row.annotation_id]; imrow=image_by_id.loc[row.image_id]
            if ann['image_id']!=row.image_id or cats[ann['category_id']]!=row.label or NAMES[row.class_id]!=row.label or json.loads(row.bbox)!=ann['bbox'] or row.filename!=imrow.filename or row.split!=imrow.split or row.scene_id!=imrow.scene_id:
                issues.append(('manifest_mismatch',row.annotation_id))
            with Image.open(PREP/row.crop) as crop, Image.open(SOURCE/row.filename) as original:
                crop.load(); original.load()
                if crop.size!=(224,224) or crop.mode!='RGB': issues.append(('crop_shape_or_mode',row.annotation_id))
                expected=ImageOps.pad(original.convert('RGB').crop(tuple(json.loads(row.crop_bounds))), (224,224), method=Image.Resampling.LANCZOS, color=(0,0,0))
                if not np.array_equal(np.asarray(crop),np.asarray(expected)): issues.append(('crop_pixel_mismatch',row.annotation_id))
        except Exception as e: issues.append(('crop_error',f'{row.annotation_id}: {e}'))
    if set(objects.annotation_id)!=set(anns): issues.append(('annotation_coverage','IDs differ from original COCO'))
    if unique_images.groupby('scene_id').split.nunique().max()>1 or unique_images.groupby('sha256').split.nunique().max()>1: issues.append(('split_leakage','scene or exact hash'))

    OUT.mkdir(); (OUT/'elongated_previews').mkdir()
    unique_images.to_csv(OUT/'images_deduplicated.csv',index=False)
    unique_objects.to_csv(OUT/'objects_deduplicated.csv',index=False)
    pd.DataFrame(duplicates,columns=['sha256','keep_image_id','duplicate_image_id','split','annotations_match']).to_csv(OUT/'duplicate_decisions.csv',index=False)
    # Paired comparison: one sample per single-label image, largest annotated box,
    # with deterministic annotation-ID tie-break; both views have the same target.
    eligible=unique_images[unique_images.labels.isin(NAMES)].image_id
    paired=unique_objects[unique_objects.image_id.isin(eligible)].copy()
    paired['box_area']=paired.bbox.map(lambda b: json.loads(b)[2]*json.loads(b)[3])
    paired=paired.sort_values(['image_id','box_area','annotation_id'],ascending=[True,False,True]).drop_duplicates('image_id')
    paired.to_csv(OUT/'paired_single_label.csv',index=False)
    # One review JPEG per candidate: original plus all COCO polygons, target box,
    # then the extracted crop. Target polygon is red, other polygons cyan.
    by_image=collections.defaultdict(list)
    for a in coco['annotations']: by_image[a['image_id']].append(a)
    for row in candidates.itertuples():
        with Image.open(SOURCE/row.filename) as src, Image.open(PREP/row.crop) as crop:
            source=src.convert('RGB'); draw=ImageDraw.Draw(source)
            for ann in by_image[row.image_id]:
                segmentation=ann.get('segmentation',[])
                if isinstance(segmentation,list):
                    for poly in segmentation:
                        if len(poly)>=6: draw.line(list(zip(poly[0::2],poly[1::2]))+[tuple(poly[:2])], fill='red' if ann['id']==row.annotation_id else 'cyan',width=3)
            x,y,w,h=json.loads(row.bbox); draw.rectangle([x,y,x+w,y+h],outline='yellow',width=3)
            source.thumbnail((640,640))
            panel=Image.new('RGB',(900,690),'white'); panel.paste(source,(0,36)); panel.paste(crop.convert('RGB'),(660,80)); d=ImageDraw.Draw(panel)
            d.text((5,5),f'annotation {row.annotation_id} | {row.label} | {row.split} | ratio {row.aspect_ratio:.1f}',fill='black')
            d.text((660,310),'224x224 padded crop',fill='black'); d.text((660,330),'red: target polygon',fill='black'); d.text((660,350),'cyan: other polygons',fill='black'); d.text((660,370),'yellow: target box',fill='black')
            panel.save(OUT/'elongated_previews'/f'{row.annotation_id}.jpg',quality=90)
    def distribution(df):
        return {s:{n:int(((df.split==s)&(df.label==n)).sum()) for n in NAMES} for s in ('train','val','test')}
    def weights(df):
        counts=df[df.split=='train'].label.value_counts(); total=int(counts.sum())
        return {n:round(total/(5*int(counts[n])),6) for n in NAMES}
    report={'original_image_count':len(images),'original_object_count':len(objects),'duplicates':duplicates,'deduplicated_images':len(unique_images),'deduplicated_objects':len(unique_objects),'paired_single_label_images':len(paired),'paired_distribution':distribution(paired),'object_distribution':distribution(unique_objects),'paired_class_weights':weights(paired),'object_class_weights':weights(unique_objects),'elongated_candidates':len(candidates),'elongated_by_class':candidates.label.value_counts().to_dict(),'issues_count':len(issues),'issues':issues,'notes':['A valid narrow crack is not removed.','Paired ROI uses the largest ground-truth box per single-label image; this is oracle localization.','Remaining augmented variants are not independent; group split is heuristic.']}
    (OUT/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
