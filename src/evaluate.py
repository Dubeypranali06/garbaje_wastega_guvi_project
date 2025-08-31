
from __future__ import annotations
import os, json, numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

from .config import load_config
from .data import build_datasets

def plot_confusion(cm, class_names, save_path):
    fig = plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation='nearest')
    plt.title('Confusion Matrix')
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha='right')
    plt.yticks(tick_marks, class_names)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches='tight')
    plt.close(fig)

def main():
    cfg = load_config()

    # Load class names
    with open(os.path.join(cfg.paths.artifacts_dir, "class_names.json"), "r") as f:
        class_names = json.load(f)

    # Build datasets
    _, _, test_ds, _ = build_datasets(cfg)

    # Load model
    model_path = os.path.join(cfg.paths.artifacts_dir, "best_model.keras")
    model = tf.keras.models.load_model(model_path)

    # Predict
    y_true, y_pred = [], []
    for batch_x, batch_y in test_ds:
        probs = model.predict(batch_x, verbose=0)
        y_pred.append(np.argmax(probs, axis=1))
        y_true.append(np.argmax(batch_y.numpy(), axis=1))
    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    # Metrics
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)
    with open(os.path.join(cfg.paths.artifacts_dir, "classification_report.txt"), "w") as f:
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_path = os.path.join(cfg.paths.artifacts_dir, "confusion_matrix.png")
    plot_confusion(cm, class_names, cm_path)
    print(f"Saved confusion matrix to {cm_path}")

if __name__ == "__main__":
    main()
