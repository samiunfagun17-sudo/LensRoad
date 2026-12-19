"""Build the two comparable ImageNet-pretrained DenseNet121 classifiers."""
import tensorflow as tf
from tensorflow import keras

CLASS_NAMES = ['Cracks', 'Damaged_Asphalt', 'Open_Manhole', 'Potholes', 'Water_Filled_Potholes']


def build_model():
    base = keras.applications.DenseNet121(include_top=False, weights='imagenet', input_shape=(224, 224, 3))
    base.trainable = False
    inputs = keras.Input((224, 224, 3))
    x = base(inputs, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(.3)(x)
    outputs = keras.layers.Dense(5, activation='softmax', kernel_regularizer=keras.regularizers.l2(.0001))(x)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.Adam(1e-4), loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model


if __name__ == '__main__':
    print('Architecture: ImageNet DenseNet121 frozen backbone, global average pooling, dropout 0.3, L2 classifier; Adam 1e-4.')
    print('Weights are loaded only when build_model() is called.')
