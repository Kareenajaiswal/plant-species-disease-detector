"""
CNN architectures for plant species + disease classification.

Two options:
  1. build_custom_cnn()   - a CNN built from scratch. Good for learning
                             and works fine on PlantVillage since it's a
                             relatively "easy" image dataset.
  2. build_transfer_model() - MobileNetV2 backbone pretrained on ImageNet,
                             fine-tuned on your data. Higher accuracy,
                             trains faster, needs less data. Recommended
                             if you want the best results with less effort.
"""

import tensorflow as tf
from tensorflow.keras import layers, models

IMG_SIZE = (160, 160)


def build_custom_cnn(num_classes, img_size=IMG_SIZE):
    model = models.Sequential([
        layers.Input(shape=(*img_size, 3)),
        layers.Rescaling(1. / 255),

        layers.Conv2D(32, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(128, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.Conv2D(256, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),

        layers.GlobalAveragePooling2D(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.4),
        layers.Dense(num_classes, activation='softmax'),
    ])
    return model


def build_transfer_model(num_classes, img_size=IMG_SIZE, fine_tune_at=100):
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*img_size, 3),
        include_top=False,
        weights='imagenet'
    )
    base.trainable = True
    # Freeze the earlier layers, fine-tune only the later ones
    for layer in base.layers[:fine_tune_at]:
        layer.trainable = False

    inputs = layers.Input(shape=(*img_size, 3))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs, outputs)
    return model
