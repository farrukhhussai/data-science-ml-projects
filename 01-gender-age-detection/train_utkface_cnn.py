"""
Train your own multi-output CNN (gender classification + age regression) on UTKFace
Author: Farrukh Hussain

Dataset: UTKFace (23k faces, filename = age_gender_race_date.jpg)
         https://www.kaggle.com/datasets/jangedoo/utkface-new
Usage:   python train_utkface_cnn.py --data path/to/UTKFace --epochs 20
Needs:   pip install tensorflow
"""
import argparse
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

IMG = 128


def load(data_dir):
    paths, ages, genders = [], [], []
    for f in os.listdir(data_dir):
        parts = f.split("_")
        if len(parts) < 4:
            continue
        paths.append(os.path.join(data_dir, f)); ages.append(float(parts[0])); genders.append(int(parts[1]))
    return np.array(paths), np.array(ages, dtype="float32"), np.array(genders, dtype="float32")


def make_ds(paths, ages, genders, training):
    def _load(p, a, g):
        img = tf.io.decode_jpeg(tf.io.read_file(p), channels=3)
        img = tf.image.resize(img, (IMG, IMG)) / 255.0
        if training:
            img = tf.image.random_flip_left_right(img)
            img = tf.image.random_brightness(img, 0.15)
        return img, {"age": a, "gender": g}
    ds = tf.data.Dataset.from_tensor_slices((paths, ages, genders))
    if training:
        ds = ds.shuffle(4096)
    return ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(64).prefetch(tf.data.AUTOTUNE)


def build_model():
    inp = layers.Input((IMG, IMG, 3))
    x = inp
    for f in [32, 64, 128, 256]:
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    age = layers.Dense(1, activation="relu", name="age")(x)
    gender = layers.Dense(1, activation="sigmoid", name="gender")(x)
    model = Model(inp, [age, gender])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss={"age": "mae", "gender": "binary_crossentropy"},
                  loss_weights={"age": 0.05, "gender": 1.0},
                  metrics={"age": "mae", "gender": "accuracy"})
    return model


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    paths, ages, genders = load(a.data)
    idx = np.random.default_rng(0).permutation(len(paths)); cut = int(.85 * len(paths))
    tr, va = idx[:cut], idx[cut:]
    model = build_model(); model.summary()
    cb = [tf.keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True),
          tf.keras.callbacks.ReduceLROnPlateau(factor=.5, patience=2)]
    model.fit(make_ds(paths[tr], ages[tr], genders[tr], True), validation_data=make_ds(paths[va], ages[va], genders[va], False),
              epochs=a.epochs, callbacks=cb)
    model.save("utkface_age_gender.keras"); print("Saved utkface_age_gender.keras")


if __name__ == "__main__":
    main()
