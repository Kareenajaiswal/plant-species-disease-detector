"""
Trains the plant species + disease classifier.

Usage:
    python train.py --data_dir data --epochs 20 --model_type transfer

Expects:
    data/train/<Species___Condition>/*.jpg
    data/val/<Species___Condition>/*.jpg
"""

import os
import json
import argparse
import tensorflow as tf

from model import build_custom_cnn, build_transfer_model, IMG_SIZE


def get_datasets(data_dir, img_size=IMG_SIZE, batch_size=32):
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=True,
        seed=42
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=img_size,
        batch_size=batch_size,
        shuffle=False
    )

    class_names = train_ds.class_names  # e.g. ['Apple___Apple_scab', ...]

    # Data augmentation (train only) — helps a lot on leaf datasets
    augment = tf.keras.Sequential([
        tf.keras.layers.RandomFlip('horizontal'),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomContrast(0.1),
    ])
    train_ds = train_ds.map(lambda x, y: (augment(x, training=True), y))

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds, class_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default='data')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--model_type', type=str, default='transfer',
                         choices=['custom', 'transfer'])
    parser.add_argument('--out_dir', type=str, default='saved_model')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    train_ds, val_ds, class_names = get_datasets(
        args.data_dir, batch_size=args.batch_size
    )
    num_classes = len(class_names)
    print(f"Found {num_classes} classes.")

    if args.model_type == 'custom':
        model = build_custom_cnn(num_classes)
    else:
        model = build_transfer_model(num_classes)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor='val_accuracy', patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3
        ),
        tf.keras.callbacks.ModelCheckpoint(
            os.path.join(args.out_dir, 'best_model.keras'),
            monitor='val_accuracy', save_best_only=True
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks
    )

    # Save final model + class names (needed at inference time)
    model.save(os.path.join(args.out_dir, 'plant_model.keras'))
    with open(os.path.join(args.out_dir, 'class_names.json'), 'w') as f:
        json.dump(class_names, f, indent=2)

    print(f"\nSaved model + class_names.json to {args.out_dir}/")

    # Quick eval summary
    val_loss, val_acc = model.evaluate(val_ds)
    print(f"Final validation accuracy: {val_acc:.4f}")


if __name__ == '__main__':
    main()
