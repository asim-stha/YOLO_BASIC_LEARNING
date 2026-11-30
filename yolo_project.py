"""
YOLO Object Detection Project - Dataset Management + Training
Dataset: African Wildlife (4 classes: buffalo, elephant, rhino, zebra) - already labeled.

Run:  python yolo_project.py
Each STEP prints what it is doing and why. Outputs go into this folder.
"""
import os
import random
import shutil
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import torch
from ultralytics import YOLO

# ----------------------------- SETTINGS -----------------------------
DATA_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/african-wildlife.zip"
DATA_DIR = Path("datasets")
CLASS_NAMES = {0: "buffalo", 1: "elephant", 2: "rhino", 3: "zebra"}
MODEL = "yolo11n.pt"   # n = nano (fast). Try yolo11s.pt later for better accuracy.
EPOCHS = 50
IMG_SIZE = 640
BATCH = 16             # lower to 8 if you get "CUDA out of memory"
SPLITS = ["train", "val", "test"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def banner(text):
    print("\n" + "=" * 70 + f"\n{text}\n" + "=" * 70)


# ----------------------------- STEP 0 -----------------------------
def check_gpu():
    banner("STEP 0: Check GPU  (WHY: training on GPU is 10-50x faster than CPU)")
    if torch.cuda.is_available():
        print("GPU found:", torch.cuda.get_device_name(0))
        return 0
    print("WARNING: No GPU detected -> training will run on CPU (very slow).")
    print("Fix: reinstall PyTorch with CUDA 12.8 (see setup instructions).")
    return "cpu"


# ----------------------------- STEP 1 -----------------------------
def download_dataset():
    banner("STEP 1: Get the dataset  (WHAT: images + YOLO .txt label files)")
    DATA_DIR.mkdir(exist_ok=True)
    zip_path = DATA_DIR / "african-wildlife.zip"
    if not any(DATA_DIR.rglob("images")):
        if not zip_path.exists():
            print("Downloading dataset (~100 MB)...")
            urllib.request.urlretrieve(DATA_URL, zip_path)
        print("Extracting...")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(DATA_DIR)
    # find the folder that contains 'images' and 'labels'
    root = next(p.parent for p in DATA_DIR.rglob("images") if (p.parent / "labels").exists())
    print("Dataset root:", root.resolve())
    return root


# ----------------------------- STEP 2 -----------------------------
def inspect_dataset(root):
    banner("STEP 2: Inspect & clean the dataset  (WHY: bad data = bad model)")
    class_counts = {s: Counter() for s in SPLITS}
    problems = []
    for split in SPLITS:
        img_dir, lbl_dir = root / "images" / split, root / "labels" / split
        if not img_dir.exists():
            continue
        images = [p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT]
        missing, empty = 0, 0
        for img in images:
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.exists():
                missing += 1
                continue
            lines = [l for l in lbl.read_text().splitlines() if l.strip()]
            if not lines:
                empty += 1
            for i, line in enumerate(lines):
                parts = line.split()
                # YOLO format: class x_center y_center width height (all 0-1)
                if len(parts) != 5:
                    problems.append(f"{lbl.name} line {i+1}: needs 5 values, got {len(parts)}")
                    continue
                cls, *box = parts
                if int(cls) not in CLASS_NAMES:
                    problems.append(f"{lbl.name} line {i+1}: unknown class {cls}")
                if any(not 0 <= float(v) <= 1 for v in box):
                    problems.append(f"{lbl.name} line {i+1}: box values must be between 0 and 1")
                class_counts[split][int(cls)] += 1
        print(f"[{split:5}] images: {len(images):5} | missing labels: {missing} | empty labels: {empty}")

    print("\nObjects per class (WHY: check balance - rare classes get detected worse):")
    for split in SPLITS:
        counts = ", ".join(f"{CLASS_NAMES[c]}={class_counts[split][c]}" for c in CLASS_NAMES)
        print(f"  {split:5}: {counts}")

    print(f"\nLabel problems found: {len(problems)}")
    for p in problems[:10]:
        print("  -", p)

    # Bar chart of class distribution (good for your report)
    x = range(len(CLASS_NAMES))
    for i, split in enumerate(SPLITS):
        plt.bar([v + i * 0.25 for v in x], [class_counts[split][c] for c in CLASS_NAMES], 0.25, label=split)
    plt.xticks([v + 0.25 for v in x], CLASS_NAMES.values())
    plt.ylabel("Number of objects"); plt.title("Class distribution per split"); plt.legend()
    plt.savefig("class_distribution.png", dpi=120, bbox_inches="tight"); plt.close()
    print("Saved: class_distribution.png")


# ----------------------------- STEP 3 -----------------------------
def visualize_labels(root, n=6):
    banner("STEP 3: Draw labels on images  (WHY: confirm boxes are actually correct)")
    out = Path("label_check"); shutil.rmtree(out, ignore_errors=True); out.mkdir()
    imgs = [p for p in (root / "images" / "train").iterdir() if p.suffix.lower() in IMG_EXT]
    for img_path in random.sample(imgs, min(n, len(imgs))):
        img = cv2.imread(str(img_path)); h, w = img.shape[:2]
        lbl = root / "labels" / "train" / (img_path.stem + ".txt")
        for line in lbl.read_text().splitlines() if lbl.exists() else []:
            cls, xc, yc, bw, bh = map(float, line.split())
            # convert normalized YOLO box -> pixel corners
            x1, y1 = int((xc - bw / 2) * w), int((yc - bh / 2) * h)
            x2, y2 = int((xc + bw / 2) * w), int((yc + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, CLASS_NAMES[int(cls)], (x1, max(y1 - 5, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imwrite(str(out / img_path.name), img)
    print(f"Saved {n} labeled images to folder: {out}/  -> open them and check the boxes")


# ----------------------------- STEP 4 -----------------------------
def write_yaml(root):
    banner("STEP 4: Create data.yaml  (WHAT: tells YOLO where data is + class names)")
    yaml_path = Path("data.yaml")
    names = "\n".join(f"  {k}: {v}" for k, v in CLASS_NAMES.items())
    yaml_path.write_text(
        f"path: {root.resolve().as_posix()}\n"
        f"train: images/train\nval: images/val\ntest: images/test\n\nnames:\n{names}\n")
    print(yaml_path.read_text())
    return yaml_path


# ----------------------------- STEP 5 -----------------------------
def train(yaml_path, device):
    banner("STEP 5: Train  (WHY pretrained: transfer learning = less data, less time)")
    model = YOLO(MODEL)
    model.train(data=str(yaml_path), epochs=EPOCHS, imgsz=IMG_SIZE, batch=BATCH,
                device=device, project="runs", name="wildlife", exist_ok=True,
                workers=2, plots=True)
    # Ask YOLO where it actually saved the best model (folder differs between versions)
    best = Path(model.trainer.best)
    print("Best model saved at:", best.resolve())
    return best


def find_existing_model():
    """If you already trained once, reuse that model instead of training again."""
    found = sorted(Path(".").rglob("best.pt"), key=os.path.getmtime, reverse=True)
    return found[0] if found else None


# ----------------------------- STEP 6 -----------------------------
def evaluate(best, yaml_path, device, root):
    banner("STEP 6: Evaluate on TEST set  (WHY: data the model has never seen)")
    model = YOLO(best)
    m = model.val(data=str(yaml_path), split="test", device=device,
                  project="runs", name="wildlife_test", exist_ok=True)
    print(f"\nPrecision: {m.box.mp:.3f}  (of boxes drawn, how many were right)")
    print(f"Recall:    {m.box.mr:.3f}  (of real animals, how many were found)")
    print(f"mAP50:     {m.box.map50:.3f}  (main score, >0.7 is good)")
    print(f"mAP50-95:  {m.box.map:.3f}  (stricter score)")

    banner("STEP 7: Predict on sample test images")
    test_imgs = [str(p) for p in (root / "images" / "test").iterdir() if p.suffix.lower() in IMG_EXT][:8]
    results = model.predict(test_imgs, save=True, device=device, project="runs", name="predictions", exist_ok=True)
    print("Test results + confusion matrix saved to:", Path(m.save_dir).resolve())
    print("Predictions saved to:", Path(results[0].save_dir).resolve())
    print("Training graphs saved to:", Path(best).parent.parent.resolve(), " (use these in your report)")


if __name__ == "__main__":   # required on Windows for multi-process data loading
    random.seed(0)
    device = check_gpu()
    root = download_dataset()
    inspect_dataset(root)
    visualize_labels(root)
    yaml_path = write_yaml(root)
    best = find_existing_model()
    if best:
        print(f"\nFound an already-trained model: {best.resolve()}")
        print("Skipping training. (Delete the 'runs' folder if you want to train again.)")
    else:
        best = train(yaml_path, device)
    evaluate(best, yaml_path, device, root)
    banner("DONE!")
