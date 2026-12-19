"""Paired full-image/ROI and all-object ROI training; requires explicit flag."""
import argparse
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.utils.class_weight import compute_class_weight
from data import HERE, dataset
from model import build_model, CLASS_NAMES


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=['paired_full','paired_roi','all_roi'],required=True)
    p.add_argument('--start-training',action='store_true')
    args=p.parse_args()
    audit=HERE/'quality_v1'
    report=json.loads((audit/'report.json').read_text())
    if report['issues_count']: raise RuntimeError('Resolve preprocessing issues before training.')
    source='objects_deduplicated.csv' if args.experiment=='all_roi' else 'paired_single_label.csv'
    frame=pd.read_csv(audit/source)
    train=frame[frame.split=='train']; val=frame[frame.split=='val']
    classes=np.arange(len(CLASS_NAMES)); weights=compute_class_weight('balanced',classes=classes,y=train.class_id)
    print('Samples:',len(train),'training,',len(val),'validation; class weights:',dict(zip(CLASS_NAMES,weights)))
    if not args.start_training:
        print('Dry check only; no model loaded or training started.'); return
    output=audit/('training_'+args.experiment); output.mkdir(exist_ok=False)
    tf.keras.utils.set_random_seed(42)
    model=build_model(); mode='full' if args.experiment=='paired_full' else 'roi'
    history=model.fit(dataset(train,mode,True),validation_data=dataset(val,mode),epochs=15,
        class_weight=dict(enumerate(map(float,weights))),
        callbacks=[keras.callbacks.ModelCheckpoint(output/'best.keras',monitor='val_loss',mode='min',save_best_only=True),
                   keras.callbacks.EarlyStopping(monitor='val_loss',mode='min',patience=4,restore_best_weights=True),
                   keras.callbacks.CSVLogger(output/'training_log.csv')])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for axis,metric in zip(axes,('accuracy','loss')):
        axis.plot(history.history[metric],label='Train'); axis.plot(history.history['val_'+metric],label='Validation')
        axis.set(xlabel='Epoch',title=metric); axis.legend()
    fig.tight_layout(); fig.savefig(output/'training_curves.png',dpi=180); plt.close(fig)


if __name__=='__main__': main()
