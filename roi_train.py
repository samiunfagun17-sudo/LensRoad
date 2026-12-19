"""Proposed paired experiment. No training occurs without --start-training.

After preprocessing approval, run separately with --mode roi and --mode full.
Both modes use the same object rows, split, optimizer and pretrained initialization.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight

from densenet121 import BASE, CLASS_NAMES, DEFAULT_ZIP

DATA = BASE / 'roi_experiment'
SOURCE = BASE / 'results' / '_dataset' / Path(DEFAULT_ZIP).stem / 'train'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', required=True, choices=['roi', 'full'])
    p.add_argument('--start-training', action='store_true', help='Explicitly start training after preprocessing review')
    args = p.parse_args()
    df = pd.read_csv(DATA / 'objects.csv')
    images = pd.read_csv(DATA / 'images.csv')
    if not args.start_training:
        print('Preparation only: no training. Objects:', df.groupby(['split','label']).size().to_string())
        return
    output = DATA / ('training_' + args.mode)
    output.mkdir(exist_ok=False)
    tf.keras.utils.set_random_seed(42)
    df['file'] = [str(DATA / x) for x in df['crop']] if args.mode == 'roi' else [str(SOURCE / x) for x in df['filename']]

    def dataset(part, training=False):
        frame = df[df['split'] == part]
        ds = tf.data.Dataset.from_tensor_slices((frame['file'].tolist(), frame['class_id'].astype('int32').to_numpy()))
        if training: ds = ds.shuffle(len(frame), seed=42, reshuffle_each_iteration=True)
        def load(path, label):
            im = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
            im.set_shape([None, None, 3])
            # Same grayscale and letterbox policy for both modes.
            im = tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(im))
            im = tf.image.resize_with_pad(im, 224, 224)
            return keras.applications.densenet.preprocess_input(im), label
        return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(16).prefetch(tf.data.AUTOTUNE)

    base = keras.applications.DenseNet121(include_top=False, weights='imagenet', input_shape=(224,224,3))
    base.trainable = False
    inp = keras.Input((224,224,3)); x = base(inp, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x); x = keras.layers.Dropout(.3)(x)
    out = keras.layers.Dense(len(CLASS_NAMES), activation='softmax', kernel_regularizer=keras.regularizers.l2(.0001))(x)
    model = keras.Model(inp,out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=.0001), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    train = df[df['split']=='train']; weights = compute_class_weight('balanced', classes=np.arange(len(CLASS_NAMES)), y=train['class_id'])
    checkpoint = output / 'best.keras'
    history = model.fit(dataset('train', True), validation_data=dataset('val'), epochs=15,
                        class_weight=dict(enumerate(map(float, weights))),
                        callbacks=[keras.callbacks.ModelCheckpoint(checkpoint, monitor='val_loss', save_best_only=True),
                                   keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True),
                                   keras.callbacks.CSVLogger(output/'training_log.csv')])
    model = keras.models.load_model(checkpoint, compile=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1,2,figsize=(12,4))
    for a,k in zip(ax,['accuracy','loss']):
        a.plot(history.history[k],label='Train'); a.plot(history.history['val_'+k],label='Validation'); a.set_title(k); a.set_xlabel('Epoch'); a.legend()
    fig.tight_layout(); fig.savefig(output/'curves.png'); plt.close(fig)
    test = df[df['split']=='test'].copy().reset_index(drop=True)
    probs = model.predict(dataset('test')); y=test['class_id'].to_numpy(); pred=np.argmax(probs,axis=1)
    report=classification_report(y,pred,labels=np.arange(len(CLASS_NAMES)),target_names=CLASS_NAMES,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(output/'object_classification_report.csv')
    cm=confusion_matrix(y,pred,labels=np.arange(len(CLASS_NAMES)))
    fig, ax=plt.subplots(figsize=(9,7)); ConfusionMatrixDisplay(cm,display_labels=CLASS_NAMES).plot(ax=ax,xticks_rotation=40); fig.tight_layout(); fig.savefig(output/'object_confusion_matrix.png'); plt.close(fig)
    # Image accuracy is restricted to single-label images, using mean per-object scores.
    # ROI aggregation assumes annotated boxes and is therefore an oracle experiment.
    scores=pd.DataFrame(probs,columns=CLASS_NAMES); scores['image_id']=test['image_id'].to_numpy()
    means=scores.groupby('image_id')[CLASS_NAMES].mean(); targets=images[images.split=='test'].set_index('image_id')['labels']
    ids=[i for i in means.index if i in targets.index and '|' not in targets.loc[i] and targets.loc[i] in CLASS_NAMES]
    metrics={'object_accuracy':float(accuracy_score(y,pred)), 'single_label_image_accuracy':float(np.mean([CLASS_NAMES[int(np.argmax(means.loc[i].to_numpy()))]==targets.loc[i] for i in ids])), 'single_label_image_count':len(ids), 'caveat':'ROI image aggregation uses ground-truth boxes; not end-to-end detection.'}
    (output/'metrics.json').write_text(json.dumps(metrics,indent=2)); print(metrics)


if __name__ == '__main__': main()
