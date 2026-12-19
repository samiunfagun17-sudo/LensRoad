"""Shared read-only dataset loading for training and evaluation."""
from pathlib import Path
import pandas as pd
import tensorflow as tf
from tensorflow import keras

HERE = Path(__file__).resolve().parent
DATA = HERE / 'prepared_v2'
SOURCE = HERE.parent / 'results' / '_dataset' / 'Multi-class Road-Surface Condition Dataset.v13i.coco-segmentation' / 'train'


def load_frame():
    return pd.read_csv(DATA / 'objects.csv')


def dataset(frame, mode, shuffle=False):
    paths = [str(DATA / p) for p in frame.crop] if mode == 'roi' else [str(SOURCE / p) for p in frame.filename]
    ds = tf.data.Dataset.from_tensor_slices((paths, frame.class_id.astype('int32').to_numpy()))
    if shuffle: ds = ds.shuffle(len(frame), seed=42, reshuffle_each_iteration=True)
    def load(path, label):
        im = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        im.set_shape([None, None, 3])
        im = tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(im))
        im = tf.image.resize_with_pad(im, 224, 224)
        return keras.applications.densenet.preprocess_input(im), label
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(16).prefetch(tf.data.AUTOTUNE)


if __name__ == '__main__':
    print(load_frame().groupby(['split', 'label']).size().to_string())
