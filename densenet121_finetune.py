"""Fine-tune the saved LensRoad classifier without changing baseline results.

Run with --check to validate inputs and the model without starting training.
The output directory must not already exist when training starts.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn.utils.class_weight import compute_class_weight

from densenet121 import BASE, CLASS_NAMES, DEFAULT_ZIP, SEED, prepare_image

BASELINE = BASE / 'results'
DATA = BASELINE / '_dataset' / Path(DEFAULT_ZIP).stem / 'train'
OUTPUT = BASE / 'results_finetuned'


def load_splits():
    labels = json.loads((BASELINE / 'class_names.json').read_text())
    if labels != CLASS_NAMES:
        raise ValueError('Saved class names do not match baseline preprocessing.')
    df = pd.read_csv(BASELINE / 'split_manifest.csv', dtype={'sha256': str})
    if df.empty or set(df['split']) != {'train', 'val', 'test'}:
        raise ValueError('Manifest must contain train, val, and test splits.')
    if df.groupby('group')['split'].nunique().max() != 1 or df.groupby('sha256')['split'].nunique().max() != 1:
        raise ValueError('Manifest contains groups or images shared across splits.')
    paths = []
    for row in df.itertuples(index=False):
        if Path(row.path).name != row.path or row.label != labels[int(row.class_id)]:
            raise ValueError(f'Invalid manifest entry: {row.path}')
        path = DATA / row.path
        if hashlib.sha256(path.read_bytes()).hexdigest() != row.sha256:
            raise ValueError(f'Image does not match manifest hash: {path}')
        paths.append(str(path))
    df['full_path'] = paths
    splits = [df.loc[df['split'] == name].copy() for name in ('train', 'val', 'test')]
    if any(set(part['class_id']) != set(range(len(labels))) for part in splits):
        raise ValueError('A split is missing one or more classes.')
    return splits


def load_model():
    model = keras.models.load_model(BASELINE / 'densenet121_best.keras', compile=False)
    candidates = [layer for layer in model.layers if isinstance(layer, keras.Model) and layer.name == 'densenet121']
    if len(candidates) != 1:
        raise ValueError('Expected exactly one DenseNet121 backbone in the checkpoint.')
    backbone = candidates[0]
    backbone.trainable = True
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= len(backbone.layers) - 40 and not isinstance(layer, keras.layers.BatchNormalization)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.00001),
                  loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model, backbone


def make_dataset(frame, training=False):
    def load_example(path, class_id):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        return prepare_image(image, tf, keras), class_id
    ds = tf.data.Dataset.from_tensor_slices(
        (frame['full_path'].tolist(), frame['class_id'].astype('int32').to_numpy()))
    if training:
        ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True)
    return ds.map(load_example, num_parallel_calls=tf.data.AUTOTUNE).batch(16).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate without training or writing output')
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    train, val, test = load_splits()
    model, backbone = load_model()
    selected = backbone.layers[-40:]
    assert all(not layer.trainable for layer in backbone.layers[:-40])
    assert all(layer.trainable == (not isinstance(layer, keras.layers.BatchNormalization)) for layer in selected)
    assert model.output_shape[-1] == len(CLASS_NAMES)
    weights = compute_class_weight('balanced', classes=np.arange(len(CLASS_NAMES)), y=train['class_id'])
    class_weights = dict(enumerate(map(float, weights)))
    print('Split sizes (train, validation, test):', len(train), len(val), len(test), flush=True)
    print('Backbone layers:', len(backbone.layers), '; selected last 40; trainable:', sum(layer.trainable for layer in selected), flush=True)
    print('Class weights:', class_weights, flush=True)
    sample, _ = next(iter(make_dataset(val).take(1)))
    print('Sample prediction shape:', model(sample[:1], training=False).shape, flush=True)
    if args.check:
        print('Check passed; no training performed.', flush=True)
        return

    # Exclusive creation prevents accidental replacement of earlier runs.
    OUTPUT.mkdir(exist_ok=False)
    (OUTPUT / 'class_names.json').write_text(json.dumps(CLASS_NAMES, indent=2))
    checkpoint = OUTPUT / 'densenet121_best.keras'
    callbacks = [keras.callbacks.ModelCheckpoint(checkpoint, monitor='val_loss', mode='min', save_best_only=True),
                 keras.callbacks.EarlyStopping(monitor='val_loss', mode='min', patience=4, restore_best_weights=True),
                 keras.callbacks.CSVLogger(OUTPUT / 'training_log.csv')]
    history = model.fit(make_dataset(train, True), validation_data=make_dataset(val), epochs=10,
                        class_weight=class_weights, callbacks=callbacks)
    model = keras.models.load_model(checkpoint, compile=False)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, precision_recall_fscore_support

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, metric in zip(axes, ('accuracy', 'loss')):
        axis.plot(history.history[metric], label='Train')
        axis.plot(history.history['val_' + metric], label='Validation')
        axis.set(xlabel='Epoch', title=metric.capitalize())
        axis.legend()
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT / 'training_curves.png', dpi=180)
    plt.close(fig)

    y_true = test['class_id'].to_numpy()
    y_pred = np.argmax(model.predict(make_dataset(test), verbose=1), axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    metrics = {'accuracy': float(accuracy_score(y_true, y_pred)), 'macro_precision': float(precision),
               'macro_recall': float(recall), 'macro_f1': float(f1),
               'best_epoch': int(np.argmin(history.history['val_loss']) + 1),
               'best_val_loss': float(min(history.history['val_loss']))}
    (OUTPUT / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    report = classification_report(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)),
                                   target_names=CLASS_NAMES, zero_division=0, output_dict=True)
    pd.DataFrame(report).T.to_csv(OUTPUT / 'classification_report.csv')
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)))
    pd.DataFrame(cm, index=CLASS_NAMES, columns=CLASS_NAMES).to_csv(OUTPUT / 'confusion_matrix.csv')
    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, xticks_rotation=40, cmap='Blues')
    fig.tight_layout()
    fig.savefig(OUTPUT / 'confusion_matrix.png', dpi=180)
    plt.close(fig)
    print('Test metrics:', json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
