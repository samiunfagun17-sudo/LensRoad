"""Local Python/CLI prediction contract. No training, networking or output files."""
import argparse
from contextlib import redirect_stdout
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DENSE = ROOT/'results_finetuned'
DETECTOR = ROOT/'RetinaNet'/'best (1).pth'


@lru_cache(maxsize=1)
def _classifier():
    import tensorflow as tf
    from densenet121 import CLASS_NAMES
    labels = json.loads((DENSE/'class_names.json').read_text())
    if labels != CLASS_NAMES:
        raise ValueError('Unexpected DenseNet121 label order')
    model = tf.keras.models.load_model(DENSE/'densenet121_best.keras', compile=False)
    return model, labels


@lru_cache(maxsize=1)
def _detector(conf):
    from RetinaNet.predict import load_model
    with redirect_stdout(sys.stderr):
        return load_model(DETECTOR, conf)


def predict_local(image, task, conf=.25):
    """Use one model in its own installed environment. Reuses loaded weights."""
    from PIL import Image, ImageOps
    if task not in ('classification','detection') or not 0 < conf < 1:
        raise ValueError('Expected classification or detection and 0 < conf < 1')
    with Image.open(image) as src:
        im = ImageOps.exif_transpose(src).convert('RGB')
    result = dict(width=im.width,height=im.height)
    if task=='classification':
        import tensorflow as tf
        import numpy as np
        from densenet121 import prepare_image
        model,labels = _classifier()
        x = prepare_image(tf.convert_to_tensor(np.asarray(im)),tf,tf.keras)
        probs = model(x[None],training=False).numpy()[0]
        if len(probs)!=len(labels) or not np.isfinite(probs).all():
            raise ValueError('Invalid classification scores')
        k = int(probs.argmax())
        result[task] = dict(model='DenseNet121',input='full_image',label=labels[k],
                            confidence=float(probs[k]),scores=dict(zip(labels,map(float,probs))))
    else:
        from RetinaNet.predict import predict as boxes
        model,device = _detector(conf)
        result[task] = dict(model='RetinaNet',threshold=conf,box_format='xyxy_pixels',
                            detections=boxes(model,device,im))
    return result


def predict(image, task='both', conf=.25):
    """Orchestrate isolated Python workers; only JSON data is returned, no files saved."""
    if task not in ('classification','detection','both') or not 0 < conf < 1:
        raise ValueError('Use classification, detection or both and 0 < conf < 1')
    path = Path(image).expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError('Expected an image file')
    tf_default = Path(os.environ.get('LOCALAPPDATA',''))/'Programs/Python/Python312/python.exe'
    workers = {
        'classification': os.environ.get('LENSROAD_DENSE_PYTHON',str(tf_default if tf_default.is_file() else sys.executable)),
        'detection': os.environ.get('LENSROAD_RETINA_PYTHON',str(ROOT/'.venv-retinanet/Scripts/python.exe')),
    }
    result = dict(schema_version=1,image=path.name)
    for key,exe in workers.items():
        if task not in ('both',key):
            continue
        args = [exe,'-B',str(Path(__file__).resolve()),str(path),'--task',key,'--conf',str(conf),'--worker']
        cp = subprocess.run(args,capture_output=True,text=True,errors='replace',timeout=180)
        if cp.returncode:
            raise RuntimeError(f'{key}: {cp.stderr.strip().splitlines()[-1] if cp.stderr.strip() else cp.returncode}')
        row = json.loads(cp.stdout)
        if 'width' in result and (row['width'],row['height'])!=(result['width'],result['height']):
            raise ValueError('Image dimensions changed during inference')
        result.update(row)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image')
    parser.add_argument('--task',choices=['both','classification','detection'],default='both')
    parser.add_argument('--conf',type=float,default=.25)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    args=parser.parse_args()
    try:
        fn = predict_local if args.worker else predict
        print(json.dumps(fn(args.image,args.task,args.conf),allow_nan=False))
    except Exception as exc:
        print(json.dumps(dict(error=str(exc))),file=sys.stderr)
        return 1
    return 0


if __name__=='__main__':
    raise SystemExit(main())
