"""Classify one supplied ROI; this script does not locate damage in a full image."""
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow import keras
from model import CLASS_NAMES


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('image',type=Path); p.add_argument('--model',type=Path,required=True); a=p.parse_args()
    model=keras.models.load_model(a.model,compile=False)
    im=tf.io.decode_image(tf.io.read_file(str(a.image)),channels=3,expand_animations=False); im.set_shape([None,None,3])
    im=tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(im)); im=tf.image.resize_with_pad(im,224,224)
    scores=model(tf.expand_dims(keras.applications.densenet.preprocess_input(im),0),training=False).numpy()[0]
    for i in np.argsort(scores)[::-1]: print(f'{CLASS_NAMES[i]}: {scores[i]:.2%}')
    print('Input must already be a damage ROI; no normal-road class or localization is provided.')


if __name__ == '__main__': main()
