
from __future__ import annotations
import os, yaml, dataclasses
from dataclasses import dataclass
from typing import Tuple, List

@dataclass
class Paths:
    raw_dir: str
    split_dir: str
    artifacts_dir: str

@dataclass
class DataCfg:
    image_size: Tuple[int, int]
    batch_size: int
    val_split: float
    test_split: float
    seed: int

@dataclass
class TrainCfg:
    epochs: int
    learning_rate: float
    backbone: str
    freeze_base: bool
    dense_units: int
    dropout: float
    label_smoothing: float
    class_weights: bool

@dataclass
class AugCfg:
    random_flip: str
    random_rotation: float
    random_zoom: float
    random_contrast: float

@dataclass
class Config:
    paths: Paths
    data: DataCfg
    training: TrainCfg
    augmentation: AugCfg

def load_config(path: str = "config.yaml") -> Config:
    with open(path, "r") as f:
        raw = yaml.safe_load(f)
    paths = Paths(**raw["paths"])
    data = DataCfg(**raw["data"])
    training = TrainCfg(**raw["training"])
    augmentation = AugCfg(**raw["augmentation"])
    return Config(paths=paths, data=data, training=training, augmentation=augmentation)
