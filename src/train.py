
from __future__ import annotations
import os, json, argparse
import tensorflow as tf
from datetime import datetime

from .config import load_config
from .data import prepare_splits, build_datasets, augmentation_layers, compute_class_weights
from .models import build_model, compile_model

def main(model_override: str | None):
    cfg = load_config()
    if model_override:
        cfg.training.backbone = model_override.lower()

    # 1) Prepare splits if split/test doesn't exist
    split_test_dir = os.path.join(cfg.paths.split_dir, "test")
    if not os.path.exists(split_test_dir) or not os.listdir(split_test_dir):
        print("Preparing train/val/test splits...")
        prepare_splits(cfg)

    # 2) Build datasets
    train_ds, val_ds, test_ds, class_names = build_datasets(cfg)
    num_classes = len(class_names)

    # Save class names
    os.makedirs(cfg.paths.artifacts_dir, exist_ok=True)
    with open(os.path.join(cfg.paths.artifacts_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f, indent=2)

    # 3) Data augmentation (applied via dataset.map so it only runs during training)
    aug = augmentation_layers(cfg)
    def apply_aug(image, label):
        return aug(image, training=True), label
    train_ds_aug = train_ds.map(apply_aug, num_parallel_calls=tf.data.AUTOTUNE)

    # 4) Model
    model = build_model(num_classes, cfg)
    model = compile_model(model, num_classes, cfg)
    model.summary()

    # 5) Callbacks
    ckpt_path = os.path.join(cfg.paths.artifacts_dir, "best_model.keras")
    ckpt = tf.keras.callbacks.ModelCheckpoint(
        ckpt_path, monitor="val_f1_score", mode="max", save_best_only=True, verbose=1
    )
    es = tf.keras.callbacks.EarlyStopping(monitor="val_f1_score", mode="max", patience=4, restore_best_weights=True)
    log_dir = os.path.join(cfg.paths.artifacts_dir, "logs", datetime.now().strftime("%Y%m%d-%H%M%S"))
    tb = tf.keras.callbacks.TensorBoard(log_dir=log_dir)

    # 6) Class weights
    class_weight = None
    if cfg.training.class_weights:
        class_weight = compute_class_weights(cfg.paths.split_dir)
        print("Class weights:", class_weight)

    # 7) Train
    history = model.fit(
        train_ds_aug,
        validation_data=val_ds,
        epochs=cfg.training.epochs,
        callbacks=[ckpt, es, tb],
        class_weight=class_weight,
        verbose=1,
    )

    # 8) Save history
    hist_path = os.path.join(cfg.paths.artifacts_dir, "history.json")
    with open(hist_path, "w") as f:
        json.dump({k:[float(x) for x in v] for k,v in history.history.items()}, f, indent=2)

    print(f"Training complete. Best model at: {ckpt_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=None, help="efficientnetb0 | mobilenetv2 | resnet50")
    args = ap.parse_args()
    main(args.model)
