"""
train_disease_model.py - train the plant disease detector.

This script is kept OUTSIDE the website on purpose. Training needs a lot of
disk, memory and time; the website only needs the small trained model file.

Why PyTorch and not TensorFlow?
    TensorFlow does not publish wheels for Python 3.14, so "pip install
    tensorflow" fails on this machine. PyTorch 2.x / torchvision do support
    Python 3.14, and MobileNetV2 transfer learning works exactly the same way.

What it does, step by step:

  1. Reads the class folders in the leaf-image dataset.
  2. Checks every image: is it readable, and is it an exact copy of an image
     we have already seen? Exact copies are removed BEFORE the split so the
     same photo can never appear in both training and test data.
  3. Splits each class 80 / 10 / 10 into train / validation / test.
  4. Trains MobileNetV2 (pre-trained on ImageNet) in two stages:
        stage 1 - the backbone is frozen, only the new classifier head learns
        stage 2 - the last blocks of the backbone are fine-tuned with a small
                  learning rate
  5. Evaluates ONCE on the untouched test set and writes an honest report.

It writes:
    models/disease_mobilenetv2.pt     the best model (used by the website)
    models/disease_labels.json        the class names, in model output order
    models/disease_metrics.json       the measured numbers
    reports/disease_report.md         a readable evaluation report

The original dataset is only ever READ. Nothing is moved or deleted.

Usage
    python training/train_disease_model.py
    python training/train_disease_model.py --epochs 3 --max-per-class 200
    python training/train_disease_model.py --dataset "D:\\some\\other\\folder"

On a slow laptop without a GPU, a full run over every image can take a long
time. Use --max-per-class for a quicker run; the report always records how
many images were actually used, so the result is never exaggerated.
"""

import argparse
import copy
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

os.environ.setdefault("TORCH_HOME", str(ROOT / ".torch-cache"))

DEFAULT_DATASET = Path(
    os.environ.get(
        "DISEASE_DATASET_DIR",
        r"C:\Users\Manish Shaware\Downloads\archive (18)\Crop Diseases",
    )
)

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
RANDOM_SEED = 42
MODEL_FILE = MODELS_DIR / "disease_mobilenetv2.pt"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the plant disease model.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="Folder containing one sub-folder per class.")
    parser.add_argument("--epochs", type=int, default=6,
                        help="Epochs for stage 1 (head training).")
    parser.add_argument("--fine-tune-epochs", type=int, default=3,
                        help="Epochs for stage 2 (backbone fine-tuning).")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-per-class", type=int, default=0,
                        help="Use at most this many images per class. 0 = all. "
                             "Handy for a quick test run on a slow laptop.")
    parser.add_argument("--fine-tune-blocks", type=int, default=3,
                        help="How many blocks at the end of MobileNetV2 to unfreeze.")
    parser.add_argument("--workers", type=int, default=4,
                        help="Background processes used to load images. Use 0 if "
                             "your machine has little memory.")
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--fine-tune-learning-rate", type=float, default=1e-5)
    return parser.parse_args()


def find_classes(dataset_dir: Path) -> list:
    """
    Return the sorted list of class folder names.

    Sorting matters! The position of a name in this list IS the number the
    model outputs, so the same sorted list is saved to disease_labels.json and
    the website reads it back. That is what keeps the labels correct.
    """
    if not dataset_dir.is_dir():
        print(f"ERROR: dataset folder not found:\n  {dataset_dir}")
        print("Pass the right path with --dataset \"C:\\path\\to\\folder\"")
        sys.exit(1)

    names = sorted(d.name for d in dataset_dir.iterdir() if d.is_dir())
    if len(names) < 2:
        print(f"ERROR: expected one sub-folder per class inside {dataset_dir}")
        sys.exit(1)
    return names


def _md5(path: Path) -> str:
    """Fingerprint of the file contents, used to spot exact duplicates."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_images(dataset_dir: Path, class_names: list, max_per_class: int) -> tuple:
    """
    Walk every class folder and build two lists: image paths and their labels.

    While doing that it reports and skips:
      * files with an unexpected extension,
      * files that Pillow cannot open (corrupt or truncated),
      * exact duplicate files (the same photo saved twice, which would
        otherwise leak between training and test data).
    """
    try:
        from PIL import Image, UnidentifiedImageError
    except ImportError:
        print("ERROR: Pillow is required. Install it with: pip install Pillow")
        sys.exit(1)

    paths, labels = [], []
    counts = Counter()
    seen_hashes = {}
    duplicate_count = 0
    corrupt_files = []
    per_class_taken = Counter()

    for label_index, name in enumerate(class_names):
        class_dir = dataset_dir / name
        files = sorted(f for f in class_dir.iterdir() if f.is_file())

        for file_path in files:
            if file_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue

            if max_per_class and per_class_taken[name] >= max_per_class:
                break

            try:
                with Image.open(file_path) as image:
                    image.verify()
            except (UnidentifiedImageError, OSError) as error:
                corrupt_files.append(f"{file_path}  ({error.__class__.__name__})")
                continue

            fingerprint = _md5(file_path)
            if fingerprint in seen_hashes:
                duplicate_count += 1
                continue
            seen_hashes[fingerprint] = file_path

            paths.append(str(file_path))
            labels.append(label_index)
            counts[name] += 1
            per_class_taken[name] += 1

        print(f"  {name:34} {counts[name]:>6} usable")

    return paths, labels, counts, corrupt_files, duplicate_count


def split_dataset(paths: list, labels: list, seed: int) -> tuple:
    """
    Split each class separately (a stratified split) so every class keeps the
    same proportions in all three sets.

    The split is done on the FINAL list of paths, after duplicates were
    removed, which is what prevents the same image appearing in two sets.

    It is done by hand instead of with sklearn because sklearn refuses to
    split a class that has only one or two photos, and we would rather keep
    those photos in training than crash in the middle of a long run.
    """
    import numpy as np

    by_class = {}
    for position, label in enumerate(labels):
        by_class.setdefault(label, []).append(position)

    rng = np.random.default_rng(seed)
    train_positions, val_positions, test_positions = [], [], []
    too_small = []

    for label in sorted(by_class):
        positions = list(by_class[label])
        rng.shuffle(positions)
        total = len(positions)

        if total < 3:
            train_positions += positions
            too_small.append(label)
            continue

        count_val = max(1, round(total * 0.10))
        count_test = max(1, round(total * 0.10))
        while count_val + count_test > total - 1 and (count_val > 1 or count_test > 1):
            if count_val >= count_test and count_val > 1:
                count_val -= 1
            elif count_test > 1:
                count_test -= 1

        test_positions += positions[:count_test]
        val_positions += positions[count_test:count_test + count_val]
        train_positions += positions[count_test + count_val:]

    def pick(indexes):
        return [paths[i] for i in indexes], [labels[i] for i in indexes]

    return {
        "train": pick(train_positions),
        "val": pick(val_positions),
        "test": pick(test_positions),
    }, too_small


def build_transforms(training: bool):
    """
    The image pipeline.

    IMPORTANT: modules/disease_detection.py builds the SAME pipeline (the
    non-training one) when the website is running. If you change the resize
    or the normalisation here, change it there too, or every prediction will
    be wrong even though the test accuracy looks fine.
    """
    from torchvision import transforms

    normalise = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    if training:
        return transforms.Compose([
            transforms.RandomResizedCrop(IMAGE_SIZE[0], scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalise,
        ])

    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE[0]),
        transforms.ToTensor(),
        normalise,
    ])


class LeafImageDataset:
    """A very small Dataset: one image file -> one tensor, plus its label."""

    def __init__(self, paths, labels, transform):
        self.paths = paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        import torch
        from PIL import Image

        try:
            with Image.open(self.paths[index]) as image:
                image = image.convert("RGB")
                tensor = self.transform(image)
        except Exception:
            tensor = torch.zeros((3, IMAGE_SIZE[0], IMAGE_SIZE[1]))

        return tensor, self.labels[index]


def make_loader(paths, labels, transform, batch_size, workers, shuffle):
    from torch.utils.data import DataLoader

    dataset = LeafImageDataset(paths, labels, transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=workers,
        persistent_workers=workers > 0,
    )


def build_model(class_count: int):
    """
    MobileNetV2 with a small new head on top.

    Transfer learning is used because the dataset is far too small to train a
    convolutional network from scratch. MobileNetV2 is small and fast, which
    suits a student laptop.
    """
    from torch import nn
    from torchvision import models
    from torchvision.models import MobileNet_V2_Weights

    model = models.mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, class_count)
    return model


def set_backbone_trainable(model, trainable: bool) -> None:
    """Freeze (or unfreeze) the whole MobileNetV2 backbone."""
    for parameter in model.features.parameters():
        parameter.requires_grad = trainable


def unfreeze_last_blocks(model, block_count: int) -> int:
    """Unfreeze only the last few blocks of the backbone."""
    blocks = list(model.features.children())
    for block in blocks[-block_count:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    return min(block_count, len(blocks))


def run_epoch(model, loader, criterion, optimizer, device, training: bool) -> tuple:
    """One pass over the data. Returns (average loss, accuracy)."""
    import torch

    model.train(training)
    total_loss = 0.0
    correct = 0
    seen = 0
    batches = len(loader)
    started = time.time()

    with torch.set_grad_enabled(training):
        for index, (images, labels) in enumerate(loader, start=1):
            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            seen += labels.size(0)

            if index % 25 == 0 or index == batches:
                speed = seen / max(time.time() - started, 1e-6)
                print(f"    batch {index:>4}/{batches}  "
                      f"loss {total_loss / seen:.4f}  "
                      f"acc {correct / seen:.4f}  "
                      f"({speed:.1f} img/s)", flush=True)

    return total_loss / seen, correct / seen


def train(args, class_names, splits) -> tuple:
    import numpy as np
    import torch
    from torch import nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")

    train_loader = make_loader(*splits["train"], build_transforms(True),
                               args.batch_size, args.workers, True)
    val_loader = make_loader(*splits["val"], build_transforms(False),
                             args.batch_size, args.workers, False)
    test_loader = make_loader(*splits["test"], build_transforms(False),
                              args.batch_size, args.workers, False)

    model = build_model(len(class_names)).to(device)

    train_labels = splits["train"][1]
    class_counts = np.bincount(train_labels, minlength=len(class_names)).astype(float)
    class_counts[class_counts == 0] = 1.0
    weights = torch.tensor(len(train_labels) / (len(class_names) * class_counts),
                           dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    history = {"stage1": [], "stage2": []}
    best_accuracy = -1.0
    best_state = None
    epochs_without_improvement = 0

    def fit(stage_name, epochs, optimizer, patience=3):
        nonlocal best_accuracy, best_state, epochs_without_improvement
        for epoch in range(1, epochs + 1):
            print(f"\n{stage_name} - epoch {epoch}/{epochs}")
            train_loss, train_acc = run_epoch(model, train_loader, criterion,
                                              optimizer, device, True)
            val_loss, val_acc = run_epoch(model, val_loader, criterion,
                                          optimizer, device, False)
            print(f"  train loss {train_loss:.4f}  acc {train_acc:.4f}   |   "
                  f"val loss {val_loss:.4f}  acc {val_acc:.4f}")

            history[stage_name].append({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_accuracy": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": round(val_acc, 4),
            })

            if val_acc > best_accuracy:
                best_accuracy = val_acc
                best_state = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
                print(f"  new best validation accuracy: {val_acc:.4f}")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    print(f"  no improvement for {patience} epochs - stopping early")
                    return True
        return False

    print("\nStage 1: training the new classification head (backbone frozen)")
    set_backbone_trainable(model, False)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.learning_rate
    )
    stopped = fit("stage1", args.epochs, optimizer)

    if not stopped and args.fine_tune_epochs > 0:
        print(f"\nStage 2: fine-tuning the last {args.fine_tune_blocks} backbone blocks")
        unfrozen = unfreeze_last_blocks(model, args.fine_tune_blocks)
        print(f"  unfroze {unfrozen} block(s)")
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=args.fine_tune_learning_rate,
        )
        fit("stage2", args.fine_tune_epochs, optimizer)

    if best_state is None:
        best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)

    return model, test_loader, history, device


def evaluate(model, loader, device) -> tuple:
    """One clean pass over the test set."""
    import numpy as np
    import torch

    model.eval()
    all_probabilities = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images.to(device))
            all_probabilities.append(torch.softmax(outputs, dim=1).cpu().numpy())
            all_labels.append(labels.numpy())

    probabilities = np.concatenate(all_probabilities)
    return np.concatenate(all_labels), probabilities


def save_model(model, class_names) -> Path:
    import torch

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "architecture": "mobilenet_v2",
            "classes": class_names,
            "image_size": list(IMAGE_SIZE),
            "imagenet_mean": IMAGENET_MEAN,
            "imagenet_std": IMAGENET_STD,
            "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        },
        MODEL_FILE,
    )
    return MODEL_FILE


def evaluate_and_save(model, test_loader, class_names, dataset_report, history,
                      splits, args, device, training_seconds) -> dict:
    import numpy as np
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    print("\nEvaluating ONCE on the held-out test set ...")
    y_true, probabilities = evaluate(model, test_loader, device)
    y_pred = np.argmax(probabilities, axis=1)

    accuracy = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    print(f"  test accuracy    = {accuracy:.4f}")
    print(f"  test macro F1    = {macro_f1:.4f}")
    print(f"  test weighted F1 = {weighted_f1:.4f}")

    report = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred).tolist()

    saved_path = save_model(model, class_names)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    labels_path = MODELS_DIR / "disease_labels.json"
    with open(labels_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "note": "The order of this list is the order of the model's output "
                        "classes. It is built from the sorted folder names of the "
                        "training dataset.",
                "image_size": list(IMAGE_SIZE),
                "preprocessing": "torchvision: Resize(256) + CenterCrop(224) + "
                                 "ToTensor + Normalize(ImageNet mean/std)",
                "n_classes": len(class_names),
                "labels": class_names,
            },
            handle,
            indent=2,
        )

    metrics = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "framework": "PyTorch (torchvision MobileNetV2)",
        "architecture": "MobileNetV2 (ImageNet weights) + Linear head",
        "image_size": list(IMAGE_SIZE),
        "preprocessing": "torchvision: Resize(256) + CenterCrop(224) + ToTensor + "
                         "Normalize(ImageNet mean/std)",
        "dataset_dir": str(args.dataset),
        "dataset_report": dataset_report,
        "split_sizes": {name: len(split[0]) for name, split in splits.items()},
        "epochs_stage1": args.epochs,
        "epochs_stage2": args.fine_tune_epochs,
        "fine_tune_blocks": args.fine_tune_blocks,
        "batch_size": args.batch_size,
        "max_per_class": args.max_per_class,
        "workers": args.workers,
        "learning_rate": args.learning_rate,
        "fine_tune_learning_rate": args.fine_tune_learning_rate,
        "random_seed": RANDOM_SEED,
        "training_seconds": round(training_seconds),
        "device": str(device),
        "n_classes": len(class_names),
        "classes": class_names,
        "test_accuracy": round(accuracy, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "classification_report": report,
        "confusion_matrix": matrix,
        "confusion_matrix_labels": class_names,
        "history": history,
        "model_file": saved_path.name,
    }
    metrics_path = MODELS_DIR / "disease_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    write_report(metrics, report, class_names, matrix)
    print(f"Saved labels   -> {labels_path}")
    print(f"Saved metrics  -> {metrics_path}")
    return metrics


def write_report(metrics: dict, report: dict, class_names: list, matrix: list) -> None:
    """A short evaluation report a student can show in a viva."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Plant Disease Model - Evaluation Report",
        "",
        f"Trained at (UTC): {metrics['trained_at_utc']}",
        f"Framework: {metrics['framework']}",
        f"Dataset: `{metrics['dataset_dir']}`",
        f"Architecture: {metrics['architecture']}",
        f"Input size: {metrics['image_size'][0]} x {metrics['image_size'][1]}",
        f"Pre-processing: `{metrics['preprocessing']}`",
        f"Trained in: {metrics['training_seconds']} seconds on {metrics['device']}",
        "",
        "## Dataset check",
        "",
        f"- Images found and used: {metrics['dataset_report']['images_used']}",
        f"- Exact duplicate files removed: {metrics['dataset_report']['duplicates_removed']}",
        f"- Unreadable / corrupt files skipped: {metrics['dataset_report']['corrupt_files_found']}",
        f"- Classes: {metrics['n_classes']}",
        f"- Limit per class (`--max-per-class`): {metrics['max_per_class'] or 'none (all images used)'}",
        "",
        "### Images per class",
        "",
        "| Class | Images used |",
        "| --- | --- |",
    ]
    for name, count in metrics["dataset_report"]["per_class_counts"].items():
        lines.append(f"| {name} | {count} |")

    lines += [
        "",
        "## Split (no image appears in more than one set)",
        "",
        "| Set | Images |",
        "| --- | --- |",
    ]
    for name, size in metrics["split_sizes"].items():
        lines.append(f"| {name} | {size} |")

    lines += [
        "",
        "## Measured test results",
        "",
        f"- **Test accuracy: {metrics['test_accuracy']:.4f}**",
        f"- **Test macro F1: {metrics['test_macro_f1']:.4f}**",
        f"- Test weighted F1: {metrics['test_weighted_f1']:.4f}",
        "",
        "These are real numbers produced by this run. They are not typed in by hand.",
        "",
        "### Per-class results",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in class_names:
        row = report.get(name)
        if not row:
            continue
        lines.append(
            f"| {name} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1-score']:.3f} | {int(row['support'])} |"
        )

    lines += [
        "",
        "## Confusion matrix",
        "",
        "Rows are the true class, columns are what the model predicted.",
        "",
        "| true \\ predicted | " + " | ".join(str(i) for i in range(len(class_names))) + " |",
        "| --- | " + " | ".join("---" for _ in class_names) + " |",
    ]
    for index, row in enumerate(matrix):
        lines.append(
            f"| **{index}** {class_names[index]} | "
            + " | ".join(str(value) for value in row)
            + " |"
        )

    lines += [
        "",
        "## Honest limitations",
        "",
        "- The model can only output the classes it was trained on. For a leaf",
        "  that is not one of them it still has to pick something, so the website",
        "  warns when the confidence is low instead of pretending to be sure.",
        "- Some classes have far fewer images than others, so their results are",
        "  weaker. Check the per-class recall above.",
        "- Photos taken in the field (uneven light, background clutter, several",
        "  leaves) are harder than the dataset photos, so real-world accuracy will",
        "  be lower than the test accuracy reported here.",
        "- No pesticide names or doses are produced anywhere. Treatments must come",
        "  from a qualified agriculture officer.",
        "",
    ]
    report_path = REPORTS_DIR / "disease_report.md"
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines))
    print(f"Saved report   -> {report_path}")


def main() -> int:
    args = parse_args()

    print("=" * 70)
    print("Training the plant disease model (MobileNetV2 transfer learning)")
    print("=" * 70)
    print(f"Dataset: {args.dataset}")

    try:
        import torch
        import torchvision
    except ImportError:
        print("\nERROR: PyTorch is not installed.")
        print("Install it with:  pip install torch torchvision")
        return 1
    print(f"torch {torch.__version__}   torchvision {torchvision.__version__}")

    class_names = find_classes(args.dataset)
    print(f"\nFound {len(class_names)} classes. Checking every image (this takes a while) ...")

    paths, labels, counts, corrupt_files, duplicates = collect_images(
        args.dataset, class_names, args.max_per_class
    )

    if len(set(labels)) < len(class_names):
        print("\nWARNING: at least one class has no usable images. Lower the value")
        print("of --max-per-class or check those folders.")

    if len(paths) < 50:
        print(f"ERROR: only {len(paths)} usable images found - too few to train.")
        return 1

    print(f"\nUsable images : {len(paths)}")
    print(f"Duplicates    : {duplicates} removed")
    print(f"Corrupt files : {len(corrupt_files)} skipped")
    for problem in corrupt_files[:10]:
        print(f"    {problem}")
    if len(corrupt_files) > 10:
        print(f"    ... and {len(corrupt_files) - 10} more")

    splits, too_small_classes = split_dataset(paths, labels, RANDOM_SEED)
    for name, (split_paths, _) in splits.items():
        print(f"{name:>6} set   : {len(split_paths)} images")
    if too_small_classes:
        names = ", ".join(class_names[i] for i in too_small_classes)
        print("WARNING: these classes had fewer than 3 images, so every image was")
        print(f"         kept for training: {names}")

    started = time.time()
    model, test_loader, history, device = train(args, class_names, splits)
    training_seconds = time.time() - started

    dataset_report = {
        "dataset_dir": str(args.dataset),
        "images_used": len(paths),
        "duplicates_removed": duplicates,
        "corrupt_files_found": len(corrupt_files),
        "corrupt_files_examples": corrupt_files[:20],
        "per_class_counts": dict(counts),
        "max_per_class": args.max_per_class,
    }

    evaluate_and_save(
        model, test_loader, class_names, dataset_report, history, splits, args,
        device, training_seconds,
    )

    print(f"\nSaved model    -> {MODEL_FILE}")
    print("Done. These are real, measured numbers - report them as they are.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
