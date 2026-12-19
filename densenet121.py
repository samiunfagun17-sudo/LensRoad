"""
LensRoad - DenseNet121 road damage classifier (ordinary Python script).

Requirements:
    python -m pip install tensorflow pandas scikit-learn matplotlib pillow

Usage:
    python densenet121.py
    python densenet121.py --data-only
    python densenet121.py --epochs 1
    python densenet121.py --predict "road.jpg"

The original COCO ZIP should be next to this script. Use --dataset to
specify a different ZIP or extracted folder. Outputs go into results/.
Only single-label images are used; there is no normal-road class.
Group splitting reduces leakage of known augmented variants but cannot
substitute for a truly independent, unaugmented test dataset.
"""

import argparse
import json
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent
DEFAULT_ZIP = "Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation.zip"
CLASS_NAMES = ["Cracks", "Damaged_Asphalt", "Open_Manhole",
               "Potholes", "Water_Filled_Potholes"]
SEED = 42


# 1. Locate and extract the dataset.
def extract_dataset(dataset, output):
    if dataset is None:
        dataset = BASE / DEFAULT_ZIP
        if not dataset.is_file():
            candidates = list(BASE.glob("*.zip"))
            if len(candidates) == 1:
                dataset = candidates[0]
    if not dataset.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset}. Put the ZIP next to this script "
            "or provide --dataset with its path.")
    if dataset.is_dir():
        root = dataset
    else:
        # Use an extraction folder specific to this archive's name.
        root = output / "_dataset" / dataset.stem
        root.mkdir(parents=True, exist_ok=True)
        print("Extracting dataset...")
        # Validate ZIP members so extraction cannot write outside root.
        with zipfile.ZipFile(dataset) as archive:
            for entry in archive.infolist():
                target = (root / entry.filename).resolve()
                if not target.is_relative_to(root.resolve()):
                    raise ValueError("Unsafe path in ZIP archive.")
            archive.extractall(root)
    if not (root / "train" / "_annotations.coco.json").is_file():
        raise FileNotFoundError("Expected train/_annotations.coco.json in dataset.")
    return root


# 2. Read COCO labels, deduplicate and make a source-group split.
def prepare_dataset(ROOT, OUT):
    import json, re, hashlib
    from collections import defaultdict
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold


    ann_file = ROOT / 'train' / '_annotations.coco.json'
    coco = json.loads(ann_file.read_text())
    category_names = {item['id']: item['name'] for item in coco['categories']}
    labels_by_image = defaultdict(set)
    for ann in coco['annotations']:
        name = category_names[ann['category_id']]
        if name in CLASS_NAMES:
            labels_by_image[ann['image_id']].add(name)

    def source_group(image):
        original = image.get('extra', {}).get('name') or image['file_name'].split('.rf.')[0]
        original = Path(original).name.lower()
        original = re.sub(r'^(copy[-_ ]of[-_ ]|copy[-_ ])+', '', original)
        return re.sub(r'([._](jpg|jpeg|png))$', '', original)

    rows = []
    for image in coco['images']:
        labels = labels_by_image[image['id']]
        if len(labels) != 1:
            continue
        path = ROOT / 'train' / image['file_name']
        label = next(iter(labels))
        rows.append({'path': str(path), 'label': label, 'class_id': CLASS_NAMES.index(label),
                     'group': source_group(image),
                     'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    df = pd.DataFrame(rows)
    print('Single-label images before deduplication:', len(df))
    print(df['label'].value_counts())

    # Link source groups sharing identical images, then remove exact copies.
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        parent[find(a)] = find(b)

    for _, sub in df.groupby('sha256'):
        groups = sub['group'].unique()
        for group in groups[1:]:
            union(groups[0], group)
    df['group'] = df['group'].map(find)
    conflicts = df.groupby('sha256')['class_id'].nunique()
    df = df[~df['sha256'].isin(conflicts[conflicts > 1].index)]
    df = df.drop_duplicates('sha256').reset_index(drop=True)
    print('After exact deduplication:', len(df))

    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = list(splitter.split(df, df['class_id'], groups=df['group']))
    df['fold'] = -1
    for fold_number, (_, held_out) in enumerate(folds):
        df.loc[held_out, 'fold'] = fold_number

    complete_folds = [
        i for i in range(10)
        if df.loc[df['fold'] == i, 'class_id'].nunique() == len(CLASS_NAMES)
    ]
    assert len(complete_folds) >= 2, 'Too few source groups with all classes; revise split.'
    val_fold, test_fold = complete_folds[:2]
    df['split'] = 'train'
    df.loc[df['fold'] == val_fold, 'split'] = 'val'
    df.loc[df['fold'] == test_fold, 'split'] = 'test'

    train_df = df[df['split'] == 'train'].copy()
    val_df = df[df['split'] == 'val'].copy()
    test_df = df[df['split'] == 'test'].copy()
    assert df.groupby('group')['split'].nunique().max() == 1
    assert df.groupby('sha256')['split'].nunique().max() == 1
    assert all(x['class_id'].nunique() == len(CLASS_NAMES) for x in [train_df, val_df, test_df])
    print(pd.crosstab(df['label'], df['split'], margins=True))

    OUT.mkdir(parents=True, exist_ok=True)
    manifest = df.copy()
    manifest['path'] = manifest['path'].map(lambda p: Path(p).name)
    manifest.to_csv(OUT / 'split_manifest.csv', index=False)
    return train_df, val_df, test_df


# 3. Convert road image to 224 x 224 with DenseNet normalization.
def prepare_image(image, tf, keras):
    image = tf.image.rgb_to_grayscale(image)
    image = tf.image.grayscale_to_rgb(image)
    image = tf.image.resize(image, (224, 224))
    return keras.applications.densenet.preprocess_input(image)


# 4. Train DenseNet121, evaluate and save the model.
def train_model(train_df, val_df, test_df, OUT, epochs, batch_size):
    import pandas as pd
    import tensorflow as tf
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from tensorflow import keras
    from sklearn.utils.class_weight import compute_class_weight

    tf.keras.utils.set_random_seed(SEED)
    print('GPUs:', tf.config.list_physical_devices('GPU'))
    IMG_SIZE = (224, 224)
    BATCH_SIZE = batch_size

    def load_example(path, class_id):
        image = tf.io.decode_jpeg(tf.io.read_file(path), channels=3)
        return prepare_image(image, tf, keras), class_id

    def make_dataset(frame, training=False):
        ds = tf.data.Dataset.from_tensor_slices(
            (frame['path'].astype(str).tolist(), frame['class_id'].astype('int32').to_numpy()))
        if training:
            ds = ds.shuffle(len(frame), seed=SEED, reshuffle_each_iteration=True)
        return ds.map(load_example, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    train_ds = make_dataset(train_df, training=True)
    val_ds = make_dataset(val_df)
    test_ds = make_dataset(test_df)
    weights = compute_class_weight('balanced', classes=np.arange(len(CLASS_NAMES)), y=train_df['class_id'])
    class_weights = {i: float(w) for i, w in enumerate(weights)}
    print('Class weights:', class_weights)

    base = keras.applications.DenseNet121(
        weights='imagenet',
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base.trainable = False
    inputs = keras.Input(shape=(224, 224, 3))
    x = base(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(len(CLASS_NAMES), activation='softmax')(x)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    BEST_MODEL = OUT / 'densenet121_best.keras'
    callbacks = [
        keras.callbacks.ModelCheckpoint(str(BEST_MODEL), monitor='val_loss', save_best_only=True),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True),
        keras.callbacks.CSVLogger(str(OUT / 'training_log.csv'))
    ]
    (OUT / 'class_names.json').write_text(json.dumps(CLASS_NAMES, indent=2))
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks
    )
    model = keras.models.load_model(str(BEST_MODEL))
    print('Saved best checkpoint:', BEST_MODEL)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for axis, metric in zip(ax, ['accuracy', 'loss']):
        axis.plot(history.history[metric], label='Train')
        axis.plot(history.history['val_' + metric], label='Validation')
        axis.set_xlabel('Epoch')
        axis.set_title(metric.capitalize())
        axis.legend()
        axis.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / 'training_curves.png', dpi=180)
    plt.close(fig)

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.metrics import precision_recall_fscore_support, ConfusionMatrixDisplay
    import time

    y_true = test_df['class_id'].to_numpy()
    probabilities = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    print('Accuracy:', round(accuracy, 4))
    print('Macro precision:', round(precision, 4))
    print('Macro recall:', round(recall, 4))
    print('Macro F1:', round(macro_f1, 4))
    report = classification_report(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)),
                                   target_names=CLASS_NAMES, zero_division=0, output_dict=True)
    print(pd.DataFrame(report).T)
    pd.DataFrame(report).T.to_csv(OUT / 'classification_report.csv')

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)))
    fig, ax = plt.subplots(figsize=(9, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, xticks_rotation=40, cmap='Blues')
    fig.tight_layout()
    fig.savefig(OUT / 'confusion_matrix.png', dpi=180)
    plt.close(fig)

    # Approximate single-image model latency (preprocessing excluded).
    sample = next(iter(test_ds))[0][:1]
    for _ in range(5):
        _ = model(sample, training=False).numpy()
    start = time.perf_counter()
    for _ in range(30):
        _ = model(sample, training=False).numpy()
    latency_ms = (time.perf_counter() - start) * 1000 / 30
    metrics = {'accuracy': accuracy, 'macro_precision': precision, 'macro_recall': recall,
               'macro_f1': macro_f1, 'model_latency_ms': latency_ms}
    (OUT / 'metrics.json').write_text(json.dumps(metrics, indent=2))
    print('Approximate model-only latency (ms):', round(latency_ms, 2))
    print("Training complete. Results saved in:", OUT)


# 5. Load the saved model to predict a new photo. No retraining required.
def predict_image(path, output):
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    model_path = output / "densenet121_best.keras"
    labels_path = output / "class_names.json"
    if not model_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError("Train the model first by running python densenet121.py.")

    import tensorflow as tf
    from tensorflow import keras
    import numpy as np
    from PIL import Image

    labels = json.loads(labels_path.read_text())
    model = keras.models.load_model(str(model_path))
    with Image.open(path) as image:
        image = np.array(image.convert("RGB"))
    batch = tf.expand_dims(prepare_image(tf.convert_to_tensor(image), tf, keras), 0)
    scores = model.predict(batch, verbose=0)[0]
    index = int(np.argmax(scores))
    print("Predicted damage:", labels[index])
    print(f"Model confidence: {scores[index]:.2%}")
    print("Note: normal roads are not a trained class. Confidence is not a guarantee.")


# 6. Run from VS Code, PyCharm or a terminal.
def main():
    parser = argparse.ArgumentParser(description="LensRoad DenseNet121")
    parser.add_argument("--dataset", type=Path, help="Original ZIP or extracted dataset folder")
    parser.add_argument("--output", type=Path, default=BASE / "results")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--data-only", action="store_true", help="Prepare the split without training")
    parser.add_argument("--predict", type=Path, help="Predict one new road image")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive.")
    out = args.output.resolve()
    if args.predict:
        predict_image(args.predict.resolve(), out)
        return
    root = extract_dataset(args.dataset, out)
    train_df, val_df, test_df = prepare_dataset(root, out)
    if args.data_only:
        print("Data preparation complete. Manifest:", out / "split_manifest.csv")
        return
    train_model(train_df, val_df, test_df, out, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
