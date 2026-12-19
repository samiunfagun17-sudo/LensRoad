"""Train approved experiments sequentially, then evaluate fixed checkpoints.

Run once from VS Code. Output is created exclusively; existing runs are safe.
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight

from data import HERE, dataset
from model import build_model, CLASS_NAMES

ROOT=HERE/'approved_training_v1'
AUDIT=HERE/'quality_v1'
EXPERIMENTS=('paired_full','paired_roi','all_roi')


def inputs(name):
    path=AUDIT/('objects_deduplicated.csv' if name=='all_roi' else 'paired_single_label.csv')
    return pd.read_csv(path)


class ManholeMonitor(keras.callbacks.Callback):
    def __init__(self, val, mode, path):
        super().__init__(); self.val=val; self.ds=dataset(val,mode); self.path=path
    def on_epoch_end(self, epoch, logs=None):
        scores=self.model.predict(self.ds,verbose=0); pred=np.argmax(scores,axis=1); truth=self.val.class_id.to_numpy()
        fp=int(np.sum((pred==2)&(truth!=2))); tn=int(np.sum(truth!=2))
        with self.path.open('a',encoding='utf8') as f:
            if epoch==0: f.write('epoch,false_positives,negative_samples,false_positive_rate\n')
            f.write(f'{epoch+1},{fp},{tn},{fp/tn:.8f}\n')
        print(f'Validation open-manhole false positives: {fp}/{tn}',flush=True)


def train_one(name):
    output=ROOT/name; output.mkdir()
    frame=inputs(name); train=frame[frame.split=='train']; val=frame[frame.split=='val']
    mode='full' if name=='paired_full' else 'roi'
    weights=compute_class_weight('balanced',classes=np.arange(5),y=train.class_id)
    print(f'\nStarting {name}: train {len(train)}, val {len(val)}, weights {weights.tolist()}',flush=True)
    keras.backend.clear_session(); keras.utils.set_random_seed(42)
    model=build_model()
    train_ds=dataset(train,mode,True); val_ds=dataset(val,mode)
    started=time.perf_counter()
    history=model.fit(train_ds,validation_data=val_ds,epochs=30,verbose=2,shuffle=False,
        class_weight=dict(enumerate(map(float,weights))),callbacks=[
            keras.callbacks.ModelCheckpoint(output/'best.keras',monitor='val_loss',mode='min',save_best_only=True),
            keras.callbacks.EarlyStopping(monitor='val_loss',mode='min',patience=5,restore_best_weights=True),
            keras.callbacks.CSVLogger(output/'training_log.csv'),ManholeMonitor(val,mode,output/'val_manhole_fp.csv')])
    duration=time.perf_counter()-started
    best=int(np.argmin(history.history['val_loss']))
    meta={'experiment':name,'seed':42,'optimizer':'Adam','learning_rate':0.0001,'epochs_limit':30,'patience':5,
          'epochs_run':len(history.epoch),'best_epoch':best+1,'best_val_loss':float(history.history['val_loss'][best]),
          'training_duration_seconds':duration,'class_weights':dict(zip(CLASS_NAMES,map(float,weights))),
          'train_samples':len(train),'validation_samples':len(val),'oracle_roi':mode=='roi'}
    (output/'training_summary.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for axis,key in zip(axes,('accuracy','loss')):
        axis.plot(history.history[key],label='Train'); axis.plot(history.history['val_'+key],label='Validation')
        axis.set(xlabel='Epoch',title=key.capitalize()); axis.grid(alpha=.3); axis.legend()
    fig.tight_layout(); fig.savefig(output/'training_curves.png',dpi=180); plt.close(fig)
    print(f'{name}: best epoch {best+1}, val_loss {meta["best_val_loss"]:.4f}, duration {duration:.1f}s',flush=True)


def evaluate(name, split):
    output=ROOT/name; frame=inputs(name); frame=frame[frame.split==split].reset_index(drop=True)
    mode='full' if name=='paired_full' else 'roi'
    model=keras.models.load_model(output/'best.keras',compile=False)
    pred=np.argmax(model.predict(dataset(frame,mode),verbose=0),axis=1); truth=frame.class_id.to_numpy()
    precision,recall,f1,_=precision_recall_fscore_support(truth,pred,average='macro',zero_division=0)
    cm=confusion_matrix(truth,pred,labels=np.arange(5)); fp=int(cm[:,2].sum()-cm[2,2]); negatives=int((truth!=2).sum())
    metrics={'experiment':name,'split':split,'unit':'object' if name=='all_roi' else 'paired_single_label_image',
             'count':len(frame),'accuracy':float(accuracy_score(truth,pred)),'macro_precision':float(precision),
             'macro_recall':float(recall),'macro_f1':float(f1),'manhole_false_positives':fp,
             'non_manhole_count':negatives,'manhole_false_positive_rate':fp/negatives,'oracle_roi':mode=='roi'}
    (output/f'{split}_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    rep=classification_report(truth,pred,labels=np.arange(5),target_names=CLASS_NAMES,zero_division=0,output_dict=True)
    pd.DataFrame(rep).T.to_csv(output/f'{split}_classification_report.csv')
    pd.DataFrame(cm,index=CLASS_NAMES,columns=CLASS_NAMES).to_csv(output/f'{split}_confusion_matrix.csv')
    fig,ax=plt.subplots(figsize=(9,7)); ConfusionMatrixDisplay(cm,display_labels=CLASS_NAMES).plot(ax=ax,xticks_rotation=40,cmap='Blues')
    fig.tight_layout(); fig.savefig(output/f'{split}_confusion_matrix.png',dpi=180); plt.close(fig)
    keras.backend.clear_session(); print(f'{name} {split}: {json.dumps(metrics)}',flush=True)
    return metrics


def main():
    report=json.loads((AUDIT/'report.json').read_text(encoding='utf8'))
    if report['issues_count']: raise RuntimeError('Audit reports unresolved preprocessing errors.')
    if ROOT.exists(): raise FileExistsError(f'Refusing to overwrite existing run: {ROOT}')
    ROOT.mkdir()
    for name in EXPERIMENTS:
        train_one(name)
        evaluate(name,'val')
    print('All training choices fixed; evaluating held-out test sets once.',flush=True)
    metrics=[]
    for name in EXPERIMENTS:
        result=evaluate(name,'test')
        result.update(json.loads((ROOT/name/'training_summary.json').read_text(encoding='utf8')))
        metrics.append(result)
    pd.DataFrame(metrics).to_csv(ROOT/'comparison_test.csv',index=False)
    print('Completed all experiments:',ROOT,flush=True)


if __name__=='__main__': main()
