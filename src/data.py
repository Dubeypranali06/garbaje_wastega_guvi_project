
from __future__ import annotations
import os, random, shutil, json, math
from typing import Dict, List, Tuple
from collections import defaultdict

import numpy as np
import tensorflow as tf

from .config import load_config

AUTOTUNE = tf.data.AUTOTUNE

def _list_images_by_class(raw_dir: str) -> Dict[str, List[str]]:
    by_class = {}
    for cls in sorted(os.listdir(raw_dir)):
        cdir = os.path.join(raw_dir, cls)
        if not os.path.isdir(cdir): 
            continue
        images = []
        for root, _, files in os.walk(cdir):
            for fn in files:
                if fn.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp")):
                    images.append(os.path.join(root, fn))
        if images:
            by_class[cls] = images
    if not by_class:
        raise RuntimeError(f"No class folders with images found under {raw_dir}")
    return by_class

def _stratified_split(paths: List[str], val_ratio: float, test_ratio: float, seed: int):
    rnd = random.Random(seed)
    perm = paths[:]
    rnd.shuffle(perm)
    n = len(perm)
    n_test = int(round(test_ratio * n))
    n_val  = int(round(val_ratio * n))
    test = perm[:n_test]
    val  = perm[n_test:n_test+n_val]
    train = perm[n_test+n_val:]
    return train, val, test

def make_split_dirs(split_dir: str, class_names: List[str]):
    for split in ["train","val","test"]:
        for cls in class_names:
            os.makedirs(os.path.join(split_dir, split, cls), exist_ok=True)

def prepare_splits(cfg=None) -> Dict[str, Dict[str,int]]:
    cfg = cfg or load_config()
    raw_dir = cfg.paths.raw_dir
    split_dir = cfg.paths.split_dir
    os.makedirs(split_dir, exist_ok=True)

    by_class = _list_images_by_class(raw_dir)
    class_names = sorted(by_class.keys())
    make_split_dirs(split_dir, class_names)

    counts = {"train": defaultdict(int), "val": defaultdict(int), "test": defaultdict(int)}
    for cls, files in by_class.items():
        tr, va, te = _stratified_split(files, cfg.data.val_split, cfg.data.test_split, cfg.data.seed)
        for src in tr:
            dst = os.path.join(split_dir, "train", cls, os.path.basename(src))
            shutil.copy2(src, dst)
            counts["train"][cls]+=1
        for src in va:
            dst = os.path.join(split_dir, "val", cls, os.path.basename(src))
            shutil.copy2(src, dst)
            counts["val"][cls]+=1
        for src in te:
            dst = os.path.join(split_dir, "test", cls, os.path.basename(src))
            shutil.copy2(src, dst)
            counts["test"][cls]+=1

    # Save split counts
    os.makedirs(cfg.paths.artifacts_dir, exist_ok=True)
    with open(os.path.join(cfg.paths.artifacts_dir, "labels_split.json"), "w") as f:
        json.dump({sp: dict(d) for sp, d in counts.items()}, f, indent=2)

    return {sp: dict(d) for sp, d in counts.items()}

def build_datasets(cfg=None):
    cfg = cfg or load_config()
    image_size = tuple(cfg.data.image_size)
    batch_size = cfg.data.batch_size
    split_dir = cfg.paths.split_dir

    def ds(split):
        return tf.keras.preprocessing.image_dataset_from_directory(
            os.path.join(split_dir, split),
            image_size=image_size,
            batch_size=batch_size,
            label_mode="categorical",
            shuffle=True,
            seed=cfg.data.seed,
        )
    train_ds = ds("train")
    val_ds = ds("val")
    test_ds = ds("test")

    class_names = train_ds.class_names

    # Prefetch
    train_ds = train_ds.cache().prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds, class_names

def augmentation_layers(cfg=None):
    cfg = cfg or load_config()
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip(cfg.augmentation.random_flip),
        tf.keras.layers.RandomRotation(cfg.augmentation.random_rotation),
        tf.keras.layers.RandomZoom(cfg.augmentation.random_zoom),
        tf.keras.layers.RandomContrast(cfg.augmentation.random_contrast),
    ], name="augment")

def compute_class_weights(split_dir: str) -> Dict[int, float]:
    # Compute weights from train split counts
    idx_by_class = {cls:i for i,cls in enumerate(sorted(os.listdir(os.path.join(split_dir,"train")))) if os.path.isdir(os.path.join(split_dir,"train",cls))}
    counts = defaultdict(int)
    for cls, idx in idx_by_class.items():
        cls_dir = os.path.join(split_dir, "train", cls)
        for root, _, files in os.walk(cls_dir):
            for fn in files:
                if fn.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp")):
                    counts[idx]+=1
    total = sum(counts.values())
    n_classes = len(idx_by_class)
    weights = {}
    for idx, cnt in counts.items():
        weights[idx] = total / (n_classes * cnt) if cnt>0 else 1.0
    return weights
