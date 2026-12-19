"""Run the approved frozen-backbone experiments with cached fixed features.

Backbone outputs are deterministic because it is frozen and no augmentation is
applied. The trainable dropout/classifier layers and losses match model.py.
"""
import json
import time
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.utils.class_weight import compute_class_weight
from data import HERE, dataset
from model import build_model, CLASS_NAMES
import run_approved_experiments as original

ROOT=HERE/'approved_training_cached_v1'
NAMES=('paired_full','paired_roi','all_roi')


class FullCheckpoint(keras.callbacks.Callback):
    def __init__(self, full, path):
        super().__init__(); self.full=full; self.path=path; self.best=float('inf')
    def on_epoch_end(self, epoch, logs=None):
        loss=logs['val_loss']
        if np.isfinite(loss) and loss < self.best:
            self.best=loss; self.full.save(self.path)


class Monitor(keras.callbacks.Callback):
    def __init__(self, x, y, path):
        super().__init__(); self.x=x; self.y=y; self.path=path
    def on_epoch_end(self,epoch,logs=None):
        pred=self.model.predict(self.x,batch_size=16,verbose=0).argmax(axis=1)
        negatives=int((self.y!=2).sum()); fp=int(((pred==2)&(self.y!=2)).sum())
        with self.path.open('a',encoding='utf8') as f:
            if epoch==0: f.write('epoch,false_positives,negative_samples,false_positive_rate\n')
            f.write(f'{epoch+1},{fp},{negatives},{fp/negatives:.8f}\n')
        print(f'Validation open-manhole false positives: {fp}/{negatives}',flush=True)


def train(name):
    out=ROOT/name; out.mkdir()
    frame=original.inputs(name); train=frame[frame.split=='train']; val=frame[frame.split=='val']
    mode='full' if name=='paired_full' else 'roi'
    weights=compute_class_weight('balanced',classes=np.arange(5),y=train.class_id)
    keras.backend.clear_session(); keras.utils.set_random_seed(42)
    full=build_model()
    pool=next(layer for layer in full.layers if isinstance(layer,keras.layers.GlobalAveragePooling2D))
    dropout=next(layer for layer in full.layers if isinstance(layer,keras.layers.Dropout))
    dense=next(layer for layer in full.layers if isinstance(layer,keras.layers.Dense))
    extractor=keras.Model(full.input,pool.output)
    inp=keras.Input((int(pool.output.shape[-1]),)); head=keras.Model(inp,dense(dropout(inp)))
    head.compile(optimizer=keras.optimizers.Adam(1e-4),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    print(f'\n{name}: caching fixed ImageNet backbone features for {len(train)} train and {len(val)} validation images',flush=True)
    started=time.perf_counter()
    x_train=extractor.predict(dataset(train,mode),verbose=1); x_val=extractor.predict(dataset(val,mode),verbose=1)
    y_train=train.class_id.to_numpy(dtype=np.int32); y_val=val.class_id.to_numpy(dtype=np.int32)
    # Verify the cached head reproduces the full model with dropout disabled.
    batch=next(iter(dataset(val.head(2),mode)))[0]
    direct=full(batch,training=False).numpy(); cached=head(extractor(batch,training=False),training=False).numpy()
    if not np.allclose(direct,cached,rtol=1e-5,atol=1e-6): raise RuntimeError('Cached feature equivalence check failed')
    print('Cached-feature inference equivalence check passed.',flush=True)
    history=head.fit(x_train,y_train,validation_data=(x_val,y_val),batch_size=16,epochs=30,verbose=2,shuffle=True,
        class_weight=dict(enumerate(map(float,weights))),callbacks=[
            FullCheckpoint(full,out/'best.keras'),
            keras.callbacks.EarlyStopping(monitor='val_loss',mode='min',patience=5,restore_best_weights=True),
            keras.callbacks.CSVLogger(out/'training_log.csv'),Monitor(x_val,y_val,out/'val_manhole_fp.csv')])
    duration=time.perf_counter()-started
    best=int(np.argmin(history.history['val_loss']))
    meta={'experiment':name,'seed':42,'optimizer':'Adam','learning_rate':.0001,'epochs_limit':30,'patience':5,
          'epochs_run':len(history.epoch),'best_epoch':best+1,'best_val_loss':float(history.history['val_loss'][best]),
          'training_duration_seconds':duration,'duration_includes_feature_extraction':True,
          'class_weights':dict(zip(CLASS_NAMES,map(float,weights))),'train_samples':len(train),
          'validation_samples':len(val),'oracle_roi':mode=='roi','backbone_features_cached':True}
    (out/'training_summary.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for axis,key in zip(axes,('accuracy','loss')):
        axis.plot(history.history[key],label='Train'); axis.plot(history.history['val_'+key],label='Validation')
        axis.set(xlabel='Epoch',title=key.capitalize()); axis.grid(alpha=.3); axis.legend()
    fig.tight_layout(); fig.savefig(out/'training_curves.png',dpi=180); plt.close(fig)
    print(f'{name}: selected epoch {best+1}; val_loss {meta["best_val_loss"]:.4f}; elapsed {duration:.1f}s',flush=True)


def main():
    if json.loads((HERE/'quality_v1'/'report.json').read_text())['issues_count']: raise RuntimeError('Unresolved audit issues')
    ROOT.mkdir(exist_ok=False); original.ROOT=ROOT
    for name in NAMES:
        train(name); original.evaluate(name,'val')
    print('Training completed; evaluating fixed checkpoints on held-out test sets.',flush=True)
    rows=[]
    for name in NAMES:
        row=original.evaluate(name,'test'); row.update(json.loads((ROOT/name/'training_summary.json').read_text())); rows.append(row)
    pd.DataFrame(rows).to_csv(ROOT/'comparison_test.csv',index=False)
    print('All experiments completed:',ROOT,flush=True)


if __name__=='__main__': main()
