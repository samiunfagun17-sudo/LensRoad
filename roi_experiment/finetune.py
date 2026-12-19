"""Fine-tune saved ROI models with distinct AdamW optimizers; --check is read-only."""
import argparse, json, time
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.utils.class_weight import compute_class_weight
from data import HERE, dataset
from model import CLASS_NAMES
import run_approved_experiments as results

ROOT=HERE/'fine_tuning_v1'
SOURCE=HERE/'approved_training_cached_v1'
NAMES=('paired_roi','all_roi')

def setup(name):
    net=keras.models.load_model(SOURCE/name/'best.keras',compile=False)
    backbone=next(l for l in net.layers if isinstance(l,keras.Model) and l.name=='densenet121')
    backbone.trainable=True
    for layer in backbone.layers:
        layer.trainable=layer.name.startswith('conv5_block') and not isinstance(layer,keras.layers.BatchNormalization)
    back=list(backbone.trainable_variables)
    head=[v for layer in net.layers if isinstance(layer,keras.layers.Dense) for v in layer.trainable_variables]
    assert back and head and all(not l.trainable for l in backbone.layers if isinstance(l,keras.layers.BatchNormalization))
    return net,backbone,back,head

class Trainer(keras.Model):
    def __init__(self,net,back,head):
        super().__init__(); self.net=net; self.back=back; self.head=head
        self.opt_back=keras.optimizers.AdamW(1e-5,weight_decay=1e-4)
        self.opt_head=keras.optimizers.AdamW(1e-4,weight_decay=1e-4)
        self.loss_tracker=keras.metrics.Mean(name='loss'); self.acc=keras.metrics.SparseCategoricalAccuracy(name='accuracy')
    @property
    def metrics(self): return [self.loss_tracker,self.acc]
    def call(self,x,training=False): return self.net(x,training=training)
    def step(self,data,training):
        x,y,w=keras.utils.unpack_x_y_sample_weight(data)
        with tf.GradientTape() as tape:
            pred=self.net(x,training=training)
            losses=keras.losses.sparse_categorical_crossentropy(y,pred)
            loss=tf.reduce_mean(losses if w is None else losses*tf.cast(w,losses.dtype))
            if self.net.losses: loss+=tf.add_n(self.net.losses)
        if training:
            grads=tape.gradient(loss,self.back+self.head)
            if any(g is None for g in grads): raise RuntimeError('Missing gradient in trainable variables')
            self.opt_back.apply_gradients(zip(grads[:len(self.back)],self.back))
            self.opt_head.apply_gradients(zip(grads[len(self.back):],self.head))
        self.loss_tracker.update_state(loss,sample_weight=tf.cast(tf.shape(y)[0],tf.float32)); self.acc.update_state(y,pred)
        return {m.name:m.result() for m in self.metrics}
    def train_step(self,data): return self.step(data,True)
    def test_step(self,data): return self.step(data,False)

class Tracking(keras.callbacks.Callback):
    def __init__(self,net,val,out): super().__init__(); self.net=net; self.val=val; self.out=out; self.best=float('inf'); self.wait=0
    def on_epoch_end(self,epoch,logs=None):
        loss=logs['val_loss']; pred=self.net.predict(dataset(self.val,'roi'),verbose=0).argmax(axis=1); y=self.val.class_id.to_numpy()
        cm=confusion_matrix(y,pred,labels=np.arange(5)); recalls=np.divide(np.diag(cm),cm.sum(axis=1),out=np.zeros(5),where=cm.sum(axis=1)!=0)
        row={'epoch':epoch+1,'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)), 'manhole_fp':int(cm[:,2].sum()-cm[2,2]),**{f'recall_{n}':float(x) for n,x in zip(CLASS_NAMES,recalls)}}
        with (self.out/'validation_monitor.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        print('Validation monitor:',json.dumps(row),flush=True)
        if loss<self.best:
            self.best=loss; self.wait=0; self.net.save(self.out/'best.keras')
        else:
            self.wait+=1
            if self.wait==2:
                for opt in (self.model.opt_back,self.model.opt_head): opt.learning_rate.assign(opt.learning_rate*.5)
                self.wait=0; print('Reduced both learning rates by half',flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--check',action='store_true'); args=p.parse_args()
    if not args.check: ROOT.mkdir(exist_ok=False)
    for name in NAMES:
        keras.backend.clear_session(); keras.utils.set_random_seed(42)
        net,base,back,head=setup(name); df=results.inputs(name); train=df[df.split=='train']; val=df[df.split=='val']
        x,y=next(iter(dataset(train.head(2),'roi')))
        with tf.GradientTape() as tape: loss=tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y,net(x,training=True)))
        grads=tape.gradient(loss,back); norm=float(tf.linalg.global_norm([g for g in grads if g is not None]))
        print(name,'trainable backbone variables',len(back),'gradient norm',norm,flush=True)
        if any(g is None for g in grads) or not np.isfinite(norm) or norm<=0: raise RuntimeError('Backbone gradients invalid')
        if args.check: continue
        out=ROOT/name; out.mkdir(); weights=compute_class_weight('balanced',classes=np.arange(5),y=train.class_id)
        model=Trainer(net,back,head); model.compile(run_eagerly=False)
        start=time.perf_counter()
        history=model.fit(dataset(train,'roi',True),validation_data=dataset(val,'roi'),epochs=30,verbose=2,class_weight=dict(enumerate(map(float,weights))),callbacks=[Tracking(net,val,out),keras.callbacks.EarlyStopping(monitor='val_loss',patience=5),keras.callbacks.CSVLogger(out/'training_log.csv')])
        meta={'best_epoch':int(np.argmin(history.history['val_loss'])+1),'epochs_run':len(history.epoch),'seconds':time.perf_counter()-start,'gradient_norm_check':norm}
        (out/'training_summary.json').write_text(json.dumps(meta,indent=2))
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for ax,k in zip(axes,('accuracy','loss')): ax.plot(history.history[k],label='train'); ax.plot(history.history['val_'+k],label='validation'); ax.set_title(k); ax.legend()
        fig.tight_layout(); fig.savefig(out/'training_curves.png'); plt.close(fig)
        results.ROOT=ROOT; results.evaluate(name,'val')
    if not args.check:
        rows=[]
        for name in NAMES:
            metrics=results.evaluate(name,'test'); metrics.update(json.loads((ROOT/name/'training_summary.json').read_text())); rows.append(metrics)
        pd.DataFrame(rows).to_csv(ROOT/'comparison_test.csv',index=False)

if __name__=='__main__': main()
