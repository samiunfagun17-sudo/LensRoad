"""Visual triage, correspondence checks and best-centered anchor coverage. Base Python."""
import io,json
from zipfile import ZipFile
import pandas as pd
import numpy as np
import cv2
from PIL import Image, ImageDraw
from audit_inference import OUT,ARCHIVE,CLASSES
from audit_data import SOURCE


def picture(z,s,i):
    return Image.open(io.BytesIO(z.read(f'images/{s}/{i}.jpg'))).convert('RGB')


def panel(tiles,name):
    canvas=Image.new('RGB',(1050,395*((len(tiles)+2)//3)),'#112231')
    for j,(im,title,subtitle) in enumerate(tiles):
        x,y=j%3*350,j//3*395
        canvas.paste(im.resize((348,348)),(x,y))
        d=ImageDraw.Draw(canvas)
        d.text((x+5,y+351),title,font_size=15)
        d.text((x+5,y+371),subtitle,fill='#93eacb',font_size=14)
    with (OUT/name).open('xb') as f:canvas.save(f,format='JPEG',quality=94)


def training(z,d):
    poly={a['id']:a['segmentation'][0] for a in json.loads(SOURCE.read_bytes())['annotations']}
    m=d[d.label=='Open_Manhole'].sort_values('fraction',ascending=False)
    choices=[86,1462,1139,*m.drop_duplicates('scene').image.iloc[:3],
             *d.sort_values('short').drop_duplicates('scene').image.iloc[:2],
             d.loc[d.fill.idxmin(),'image'],*d[d['flags'].str.contains('crossing',na=False)].image.unique()]
    tiles=[]
    for i in dict.fromkeys(choices):
        im=picture(z,'train',i)
        pen=ImageDraw.Draw(im);g=d[d.image==i].sort_values('fraction',ascending=False)
        for a in g.itertuples():
            pen.rectangle((a.x,a.y,a.x+a.w,a.y+a.h),outline='#ffc350',width=4)
            pen.polygon(poly[a.id],outline='#00f4c4',width=2)
        a=g.iloc[0]
        tiles.append((im,f"Image {i} | {len(g)} boxes | {a.label}",f"Largest #{a.id}: {a.w:.1f} x {a.h:.1f} px | {a.fraction:.1%}"))
    panel(tiles,'training.jpg')
    cfg=json.loads((OUT/'model.json').read_text())
    shapes=np.array([(s/r**.5,s*r**.5) for sizes in cfg['anchors'] for s in sizes for r in cfg['ratios'][0]])
    shapes=np.round(shapes/2)*2
    boxes=d[['w','h']].to_numpy()[:,None,:]
    inter=np.minimum(boxes,shapes).prod(axis=-1)
    best=(inter/(boxes.prod(axis=-1)+shapes.prod(axis=-1)-inter)).max(axis=1)
    print('Even centered <0.5:',d[best<.5].label.value_counts())


def correspond(z,interior=False):
    cv2.setNumThreads(2)
    sift=cv2.SIFT_create(nfeatures=900)
    pairs=pd.read_csv(OUT/'pairs.csv')
    data=[]
    for a in pairs[(pairs.split_a!=pairs.split_b)|((pairs.a==86)&(pairs.b==1462))].itertuples():
        x=np.array(picture(z,a.split_a,a.a).convert('L'))
        y=np.array(picture(z,a.split_b,a.b).convert('L'))
        if interior:
            x=x[75:-75,50:-50]
            y=y[75:-75,50:-50]
        k,u=sift.detectAndCompute(x,None)
        best=(0,0,'')
        for t,img in [('none',y),('horizontal',y[:,::-1]),('vertical',y[::-1]),('both',y[::-1,::-1])]:
            l,v=sift.detectAndCompute(img,None)
            good=[m for m,n in cv2.BFMatcher().knnMatch(u,v,k=2) if m.distance<.75*n.distance]
            if len(good)<5:continue
            p=np.float32([k[m.queryIdx].pt for m in good])
            q=np.float32([l[m.trainIdx].pt for m in good])
            _,mask=cv2.findHomography(p,q,cv2.RANSAC,4)
            if mask is not None:
                pts=p[mask.ravel()>0]
                if len(pts):best=max(best,(len(pts),cv2.contourArea(cv2.convexHull(pts))/640**2,t))
        data.append((a.a,a.b,a.split_a,a.split_b,*best))
    report=pd.DataFrame(data,columns=['a','b','split_a','split_b','inliers','spread','flip']).sort_values('inliers',ascending=False)
    report.to_csv(OUT/('interior.csv' if interior else 'registration.csv'),index=False,mode='x')
    print(report.head(10))


def errors(z):
    rows=pd.read_csv(OUT/'matches.csv')
    rows=rows[(rows.score>=.25)&(rows.type!='TP')].sort_values('score',ascending=False)
    tiles=[]
    for label in CLASSES:
        for a in rows[rows.label==label].drop_duplicates('scene').iloc[:3].itertuples():
            im=picture(z,'val',a.image)
            pen=ImageDraw.Draw(im)
            for obj in json.loads((OUT/f'val/{a.image}.json').read_text())['gt']:
                pen.rectangle(obj['xyxy'],outline='#37ff9c',width=4)
            pen.rectangle(json.loads(a.box),outline='#ff4848',width=5)
            tiles.append((im,f"#{a.image} | {a.label} {a.score:.1%}",f"{a.type} | nearest {a.nearest} {a.iou:.2f}"))
    panel(tiles,'validation_errors.jpg')


if __name__=='__main__':
    with ZipFile(ARCHIVE) as z:
        if not (OUT/'training.jpg').exists():
            training(z,pd.read_csv(OUT/'geometry.csv').query("split=='train'"))
        if not (OUT/'registration.csv').exists():correspond(z)
        if not (OUT/'interior.csv').exists():correspond(z,True)
        if (OUT/'matches.csv').exists() and not (OUT/'validation_errors.jpg').exists():errors(z)
