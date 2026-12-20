"""LensRoad RetinaNet. Run python predict.py or python predict.py road.jpg."""
from pathlib import Path
import os
import json
import argparse
from datetime import datetime
from PIL import Image, ImageDraw, ImageOps, ImageFont

HERE = Path(__file__).resolve().parent
CLASSES = ['Cracks','Damaged_Asphalt','Open_Manhole','Potholes','Water_Filled_Potholes']
COLORS = ['#ffe168','#64e6ca','#ff9fa2','#87ccff','#dfaaff']

def load_model(path, threshold):
    import torch
    from torchvision.models.detection import retinanet_resnet50_fpn_v2
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('classes') != CLASSES or state.get('epoch') != 12:
        raise ValueError('Select the LensRoad epoch 12 checkpoint best (1).pth')
    model = retinanet_resnet50_fpn_v2(weights=None, weights_backbone=None,
        num_classes=6, min_size=640, max_size=1024, score_thresh=threshold,
        detections_per_img=100)
    model.load_state_dict(state['weights'], strict=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('Epoch 12 loaded on',device)
    return model.to(device).eval(), device

def predict(model, device, image):
    import torch
    from torchvision.transforms.functional import to_tensor
    with torch.inference_mode():
        result = model([to_tensor(image).to(device)])[0]
    return [dict(label=CLASSES[i-1],confidence=score,xyxy=box)
            for i,score,box in zip(result['labels'].tolist(),result['scores'].tolist(),
                                   result['boxes'].tolist()) if 1 <= i <= 5]

def annotate(im, rows):
    im = im.copy()
    draw = ImageDraw.Draw(im)
    size = max(12,min(48,round(im.width/55)))
    font = ImageFont.load_default(size=size)
    # Preserve conflicting class predictions; do not silently suppress them.
    for row in reversed(rows):
        x,y,r,b = row['xyxy']
        color = COLORS[CLASSES.index(row['label'])]
        draw.rectangle((x,y,r,b),outline=color,width=max(2,size//7))
    labels = []
    for row in rows:
        x,y,r,b = row['xyxy']
        color = COLORS[CLASSES.index(row['label'])]
        text = row['label'].replace('_',' ') + f" {row['confidence']:.0%}"
        w = draw.textlength(text,font=font)+10
        x = max(0,min(x,im.width-w))
        h = size + 8
        candidates = [y-h-2, b+2, y-h*2-4, b+h+4]
        candidates.extend(range(0,im.height-h+1,h+2))
        for top in candidates:
            if 0 <= top <= im.height-h and all(
                x+w < left or x > right or top+h < above or top > below
                for left,above,right,below in labels
            ):
                y = top
                break
        else:
            y = max(0,y-h)
        labels.append((x,y,x+w,y+h))
        draw.rectangle(labels[-1],fill=color)
        draw.text((x+4,y+2),text,font=font,fill='#0e1c33')
    return im

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image',nargs='?')
    parser.add_argument('--weights',type=Path,default=HERE/'best (1).pth')
    parser.add_argument('--conf',type=float,default=0.25)
    args = parser.parse_args()
    if not 0 < args.conf < 1:
        parser.error('Use a confidence threshold between 0 and 1')
    if not args.image:
        from tkinter import Tk, filedialog
        root = Tk()
        root.withdraw()
        args.image = filedialog.askopenfilename(title='Choose a road image')
        root.destroy()
        if not args.image:
            return
    path = Path(args.image).expanduser()
    if not path.is_file():
        parser.error(f'Image not found: {path.resolve()}')
    if not args.weights.is_file():
        parser.error(f'Checkpoint not found: {args.weights.resolve()}. Supply --weights with the local .pth path.')
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src).convert('RGB')
    model, device = load_model(args.weights,args.conf)
    rows = predict(model,device,im)
    # A separate run folder prevents same-name inputs from overwriting prior predictions.
    folder = HERE/'results'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True, exist_ok=False)
    base = folder/(path.stem+'_prediction')
    output = Path(str(base)+'.jpg')
    annotate(im,rows).save(output,quality=95)
    Path(str(base)+'.json').write_text(json.dumps(dict(image=path.name,
        width=im.width,height=im.height,threshold=args.conf,detections=rows),indent=2),encoding='utf-8')
    for row in rows:
        print(row['label'],f"{row['confidence']:.1%}")
    if not rows:
        print('No detections above the threshold. Damage may still be present.')
    print('Saved',output)
    if os.name == 'nt':
        try:
            os.startfile(output)
        except OSError as exc:
            print(f'Could not open the saved image in the default viewer: {exc}')


if __name__ == '__main__':
    main()
