
from __future__ import annotations
import json, os
from typing import Tuple
import tensorflow as tf
import tensorflow_addons as tfa

from .config import load_config
from .data import augmentation_layers

def _get_backbone(name: str, input_tensor, trainable: bool):
    name = name.lower()
    if name == "mobilenetv2":
        base = tf.keras.applications.MobileNetV2(include_top=False, input_tensor=input_tensor, weights="imagenet", pooling="avg")
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input
    elif name == "resnet50":
        base = tf.keras.applications.ResNet50(include_top=False, input_tensor=input_tensor, weights="imagenet", pooling="avg")
        preprocess = tf.keras.applications.resnet50.preprocess_input
    elif name == "efficientnetb0":
        base = tf.keras.applications.EfficientNetB0(include_top=False, input_tensor=input_tensor, weights="imagenet", pooling="avg")
        preprocess = tf.keras.applications.efficientnet.preprocess_input
    else:
        raise ValueError(f"Unknown backbone: {name}")
    base.trainable = trainable
    return base, preprocess

def build_model(num_classes: int, cfg=None) -> tf.keras.Model:
    cfg = cfg or load_config()
    image_size = tuple(cfg.data.image_size)
    inputs = tf.keras.Input(shape=(*image_size, 3), name="input_image")

    # Preprocessing (resize + preprocess) embedded into the model
    x = tf.keras.layers.Resizing(*image_size, name="resize")(inputs)

    # Add augmentation only for training via a flag at call time
    aug = augmentation_layers(cfg)
    x = tf.keras.layers.Lambda(lambda im: im, name="identity")(x)  # placeholder (aug applied in training via model.fit)

    # Backbone with proper preprocess
    backbone, preprocess_fn = _get_backbone(cfg.training.backbone, x, trainable=not cfg.training.freeze_base)
    x = tf.keras.layers.Lambda(preprocess_fn, name="preprocess")(x)
    x = backbone(x)

    # Head
    x = tf.keras.layers.Dropout(cfg.training.dropout)(x)
    x = tf.keras.layers.Dense(cfg.training.dense_units, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=f"{cfg.training.backbone}_waste_classifier")
    return model

def compile_model(model: tf.keras.Model, num_classes: int, cfg=None):
    cfg = cfg or load_config()
    opt = tf.keras.optimizers.Adam(learning_rate=cfg.training.learning_rate)
    metrics = [
        tf.keras.metrics.CategoricalAccuracy(name="accuracy"),
        tfa.metrics.F1Score(num_classes=num_classes, average="macro", name="f1_score"),
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall"),
    ]
    loss = tf.keras.losses.CategoricalCrossentropy(label_smoothing=cfg.training.label_smoothing)
    model.compile(optimizer=opt, loss=loss, metrics=metrics)
    return model
