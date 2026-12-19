"""Train a paired ROI or full-image experiment only after explicit approval."""
import argparse
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.utils.class_weight import compute_class_weight
from data import HERE, dataset, load_frame
from model import build_model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['roi','full'],required=True)
    p.add_argument('--start-training',action='store_true')
    args=p.parse_args()
    df=load_frame()
    print(df.groupby(['split','label']).size().to_string())
    if not args.start_training:
        print('Check only; no model initialized and no training performed.')
        return
    out=HERE/('training_'+args.mode)
    out.mkdir(exist_ok=False)
    tf.keras.utils.set_random_seed(42)
    model=build_model()
    train=df[df.split=='train']; val=df[df.split=='val']
    weights=compute_class_weight('balanced',classes=np.arange(5),y=train.class_id)
    history=model.fit(dataset(train,args.mode,True),validation_data=dataset(val,args.mode),epochs=15,
        class_weight=dict(enumerate(map(float,weights))),
        callbacks=[keras.callbacks.ModelCheckpoint(out/'best.keras',monitor='val_loss',save_best_only=True),
                   keras.callbacks.EarlyStopping(monitor='val_loss',patience=4,restore_best_weights=True),
                   keras.callbacks.CSVLogger(out/'training_log.csv')])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for axis,k in zip(axes,('accuracy','loss')):
        axis.plot(history.history[k],label='Train'); axis.plot(history.history['val_'+k],label='Validation')
        axis.set(xlabel='Epoch',title=k); axis.legend()
    fig.tight_layout(); fig.savefig(out/'training_curves.png',dpi=180); plt.close(fig)
    print('Finished; evaluate validation with evaluate.py before any test evaluation.')


if __name__=='__main__': main()
