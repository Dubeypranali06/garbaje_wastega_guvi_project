
from __future__ import annotations
import os, random, json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from collections import Counter

from .config import load_config
from .data import prepare_splits

def count_by_class(root):
    counts = {}
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir): continue
        n = 0
        for r,_,fs in os.walk(cdir):
            for f in fs:
                if f.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp")):
                    n+=1
        counts[cls]=n
    return counts

def plot_class_counts(counts, save_path, title):
    fig = plt.figure(figsize=(8,5))
    cls = list(counts.keys())
    vals = [counts[c] for c in cls]
    plt.bar(cls, vals)
    plt.title(title)
    plt.ylabel("Image count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

def sample_grid(root, save_path, n_per_class=4, img_size=(128,128)):
    random.seed(42)
    fig = plt.figure(figsize=(10, 2.5*len(os.listdir(root))))
    idx = 1
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir): continue
        images = []
        for r,_,fs in os.walk(cdir):
            for f in fs:
                if f.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp")):
                    images.append(os.path.join(r,f))
        random.shuffle(images)
        for p in images[:n_per_class]:
            try:
                im = Image.open(p).convert("RGB").resize(img_size)
                plt.subplot(len(os.listdir(root)), n_per_class, idx)
                plt.imshow(im)
                plt.axis("off")
                if idx % n_per_class == 1:
                    plt.ylabel(cls)
                idx += 1
            except Exception:
                pass
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

def pixel_histogram(root, save_path):
    # Sample up to 400 images for a quick histogram
    paths = []
    for cls in sorted(os.listdir(root)):
        cdir = os.path.join(root, cls)
        if not os.path.isdir(cdir): continue
        for r,_,fs in os.walk(cdir):
            for f in fs:
                if f.lower().endswith((".jpg",".jpeg",".png",".bmp",".webp")):
                    paths.append(os.path.join(r,f))
    random.seed(42)
    random.shuffle(paths)
    paths = paths[:400]

    vals = []
    for p in paths:
        try:
            im = Image.open(p).convert("RGB")
            arr = np.asarray(im, dtype=np.float32) / 255.0
            vals.extend(arr.flatten().tolist())
        except Exception:
            pass
    if not vals:
        return
    fig = plt.figure(figsize=(8,5))
    plt.hist(vals, bins=50)
    plt.title("Pixel intensity histogram (sample)")
    plt.xlabel("Intensity [0..1]")
    plt.ylabel("Frequency")
    plt.tight_layout()
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)

def main():
    cfg = load_config()
    # Create splits (safe to re-run; only creates if missing)
    split_test_dir = os.path.join(cfg.paths.split_dir, "test")
    if not os.path.exists(split_test_dir) or not os.listdir(split_test_dir):
        print("Preparing train/val/test splits...")
        prepare_splits(cfg)

    # Counts
    for split in ["train","val","test"]:
        root = os.path.join(cfg.paths.split_dir, split)
        counts = count_by_class(root)
        out = os.path.join(cfg.paths.artifacts_dir, f"class_counts_{split}.png")
        plot_class_counts(counts, out, f"Class counts — {split}")
        print(f"Saved {out}")

    # Sample grid (from train)
    sample_grid(os.path.join(cfg.paths.split_dir,"train"),
                os.path.join(cfg.paths.artifacts_dir, "sample_grid.png"))

    # Pixel histogram (train)
    pixel_histogram(os.path.join(cfg.paths.split_dir,"train"),
                    os.path.join(cfg.paths.artifacts_dir, "pixel_histogram.png"))

if __name__ == "__main__":
    main()
