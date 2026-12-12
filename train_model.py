import os
import json
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

CONFIG = {
    "datasets": [
        "data/images_categorised",
        "data/augmented_images",
        "data/Modern characters",
        "data/Tamil Inscription Character Dataset",
    ],
    "batch_size":    32,    # ↑ from 16 → better gradient stability with larger dataset
    "epochs":        50,    # ↑ from 30 → covers 3 warm-restart cycles (10+20+20)
    "lr_initial":    3e-4,  # slightly lower for B3 which is a bigger model
    "lr_backbone":   5e-5,  # separate (lower) LR for unfrozen backbone layers
    "weight_decay":  5e-3,
    "train_split":   0.80,  # more train data now that we have a large combined set
    "img_size":      224,   # ↑ from 128 → EfficientNet-B3 optimal resolution
    "mixup_alpha":   0.4,
    "cutmix_alpha":  1.0,   # NEW: CutMix — complements MixUp, great for texture tasks
    "cutmix_prob":   0.5,   # probability of using CutMix vs MixUp per batch
    "grad_clip":     1.0,
    "label_smooth":  0.10,  # reduced from 0.15 — bigger dataset tolerates less smoothing
    "model_save":    "tamil_inscription_model.pth",
    "metrics_save":  "training_metrics.json",
    "plot_save":     "training_plot.png",
}

# ─────────────────────────────────────────────────────────────────────────────
#  UNIFIED CLASS MAP  (27 inscription character classes)
#  Maps Tamil unicode folder names → integer index 0..26
# ─────────────────────────────────────────────────────────────────────────────
TAMIL_MAPPING = {
    "அ": 0,  "ஆ": 1,  "இ": 2,  "ஈ": 3,  "உ": 4,  "ஊ": 5,
    "எ": 6,  "ஏ": 7,  "ஐ": 8,  "ஒ": 9,  "ஓ": 10, "ஔ": 11,
    "க": 12, "ங": 13, "ச": 14, "ஞ": 15, "ட": 16, "ண": 17,
    "த": 18, "ந": 19, "ப": 20, "ம": 21, "ய": 22, "ர": 23,
    "ல": 24, "வ": 25, "ழ": 26,
}

# ─────────────────────────────────────────────────────────────────────────────
#  TRANSFORMS
# ─────────────────────────────────────────────────────────────────────────────
_mean = [0.485, 0.456, 0.406]
_std  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((CONFIG["img_size"] + 32, CONFIG["img_size"] + 32)),
    transforms.RandomCrop(CONFIG["img_size"]),
    transforms.RandomRotation(degrees=30),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.15),
    transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.3, hue=0.05),
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), shear=10),
    transforms.ToTensor(),
    transforms.Normalize(_mean, _std),
    transforms.RandomErasing(p=0.4, scale=(0.02, 0.25)),
])

val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((CONFIG["img_size"], CONFIG["img_size"])),
    transforms.ToTensor(),
    transforms.Normalize(_mean, _std),
])


# ─────────────────────────────────────────────────────────────────────────────
#  DATASET
# ─────────────────────────────────────────────────────────────────────────────
class CustomInscriptionDataset(torch.utils.data.Dataset):
    """
    Combines multiple dataset folders with heterogeneous folder naming schemes:
      • Numeric folders (0-26)  → images_categorised / Modern characters
      • Tamil unicode folders   → Tamil Inscription Character Dataset
    Only folders that resolve to a valid class index (0–26) are included.
    """
    def __init__(self, dset_dirs, transform=None):
        self.samples: list[tuple[str, int]] = []
        self.transform = transform
        self.class_to_idx = {str(i): i for i in range(27)}

        for dset_dir in dset_dirs:
            if not os.path.exists(dset_dir):
                print(f"  [SKIP] '{dset_dir}' not found.")
                continue

            accepted = 0
            for folder_name in sorted(os.listdir(dset_dir)):
                folder_path = os.path.join(dset_dir, folder_name)
                if not os.path.isdir(folder_path):
                    continue

                # Resolve class index
                class_idx = None
                if folder_name.isdigit():
                    n = int(folder_name)
                    if 0 <= n <= 26:
                        class_idx = n
                elif folder_name in TAMIL_MAPPING:
                    class_idx = TAMIL_MAPPING[folder_name]

                if class_idx is None:
                    continue  # skip unmapped folders (compound glyphs, etc.)

                for img_name in os.listdir(folder_path):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                        self.samples.append((os.path.join(folder_path, img_name), class_idx))
                        accepted += 1

            print(f"  Loaded '{dset_dir}': {accepted} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert('RGB')
        except Exception:
            img = Image.new('RGB', (CONFIG["img_size"], CONFIG["img_size"]), (128, 128, 128))
        if self.transform:
            img = self.transform(img)
        return img, label


def load_split_dataset():
    """Stratified 80/20 train/val split + balanced WeightedRandomSampler for training."""
    # Load once without transform just to enumerate samples & compute splits
    base_ds = CustomInscriptionDataset(CONFIG["datasets"])
    if len(base_ds) == 0:
        raise RuntimeError("No images found — check that dataset paths exist!")

    # Group sample indices by class
    class_indices: dict[int, list[int]] = {}
    for idx, (_, label) in enumerate(base_ds.samples):
        class_indices.setdefault(label, []).append(idx)

    train_idx, val_idx = [], []
    for label in sorted(class_indices):
        idxs = class_indices[label]
        g    = torch.Generator().manual_seed(42 + label)
        perm = torch.randperm(len(idxs), generator=g).tolist()
        cut  = max(1, int(len(idxs) * CONFIG["train_split"]))
        train_idx.extend(idxs[p] for p in perm[:cut])
        val_idx.extend(  idxs[p] for p in perm[cut:])

    # Reuse base_ds with transforms applied via Subset — avoids triple loading
    base_ds.transform = train_transform
    train_ds = Subset(base_ds, train_idx)

    val_base = CustomInscriptionDataset(CONFIG["datasets"], transform=val_transform)
    val_ds   = Subset(val_base, val_idx)

    # ── Weighted sampler — prevents majority classes from dominating ───────────
    label_counts = [0] * 27
    for i in train_idx:
        label_counts[base_ds.samples[i][1]] += 1
    class_weight   = [1.0 / max(c, 1) for c in label_counts]
    sample_weights = [class_weight[base_ds.samples[i][1]] for i in train_idx]
    sampler = WeightedRandomSampler(
        weights=sample_weights, num_samples=len(train_idx), replacement=True
    )

    print(f"\n  Total images : {len(base_ds)}")
    print(f"  Train        : {len(train_idx)}")
    print(f"  Val          : {len(val_idx)}")
    label_counts_sorted = sorted(enumerate(label_counts), key=lambda x: x[1])
    weakest = [(c, n) for c, n in label_counts_sorted if n < 20]
    if weakest:
        print(f"  ⚠  Classes with < 20 train images: {weakest}")

    return train_ds, val_ds, base_ds.class_to_idx, sampler


def build_model(num_classes: int) -> nn.Module:
    """
    EfficientNet-B3 with a deeper, regularised classification head.
    Two-phase training: early epochs freeze the backbone, later epochs unfreeze.
    NOTE: head structure must stay in sync with recognition.py._build_head().
    """
    model = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.DEFAULT)

    # Phase-1: freeze entire backbone (unfreeze later via unfreeze_backbone())
    for param in model.features.parameters():
        param.requires_grad = False

    in_features = model.classifier[1].in_features   # 1536 for B3
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(in_features, 512),
        nn.SiLU(),
        nn.BatchNorm1d(512),
        nn.Dropout(p=0.3),
        nn.Linear(512, 256),
        nn.SiLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes),
    )
    return model


def unfreeze_backbone(model: nn.Module, from_block: int = 4):
    """Phase-2: unfreeze feature blocks from_block onwards for fine-tuning."""
    for param in model.features[from_block:].parameters():
        param.requires_grad = True
    print(f"  [Unfreeze] EfficientNet-B3 blocks {from_block}+ now trainable.")


# ─────────────────────────────────────────────────────────────────────────────
#  AUGMENTATION  — MixUp + CutMix
# ─────────────────────────────────────────────────────────────────────────────
def mixup_batch(images, labels, alpha):
    lam   = float(np.random.beta(alpha, alpha))
    perm  = torch.randperm(images.size(0), device=images.device)
    mixed = lam * images + (1.0 - lam) * images[perm]
    return mixed, labels, labels[perm], lam


def rand_bbox(size, lam):
    """CutMix helper: return a random bounding box with area ≈ (1-lam)*total."""
    W, H = size[2], size[3]
    cut_rat = np.sqrt(1.0 - lam)
    cut_w, cut_h = int(W * cut_rat), int(H * cut_rat)
    cx, cy = np.random.randint(W), np.random.randint(H)
    x1 = max(cx - cut_w // 2, 0);  x2 = min(cx + cut_w // 2, W)
    y1 = max(cy - cut_h // 2, 0);  y2 = min(cy + cut_h // 2, H)
    return x1, y1, x2, y2


def cutmix_batch(images, labels, alpha):
    lam  = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(images.size(0), device=images.device)
    x1, y1, x2, y2 = rand_bbox(images.size(), lam)
    mixed = images.clone()
    mixed[:, :, x1:x2, y1:y2] = images[perm, :, x1:x2, y1:y2]
    # Adjust lambda based on actual pixel area
    lam = 1.0 - (x2 - x1) * (y2 - y1) / (images.size(2) * images.size(3))
    return mixed, labels, labels[perm], lam


def mixed_loss(criterion, outputs, labels_a, labels_b, lam):
    return lam * criterion(outputs, labels_a) + (1.0 - lam) * criterion(outputs, labels_b)


# ─────────────────────────────────────────────────────────────────────────────
#  VALIDATION
# ─────────────────────────────────────────────────────────────────────────────
def validate(model, loader, criterion, device):
    model.eval()
    val_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            val_loss += criterion(outputs, labels).item()
            _, predicted = outputs.max(1)
            total   += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return val_loss / max(len(loader), 1), 100.0 * correct / max(total, 1)


def per_class_accuracy(model, loader, num_classes, device):
    model.eval()
    correct = [0] * num_classes
    total   = [0] * num_classes
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            _, predicted = model(images).max(1)
            for pred, lbl in zip(predicted, labels):
                total[lbl.item()]   += 1
                correct[lbl.item()] += int(pred == lbl)
    return [100.0 * correct[i] / total[i] if total[i] > 0 else 0.0
            for i in range(num_classes)]


# ─────────────────────────────────────────────────────────────────────────────
#  TRAINING
# ─────────────────────────────────────────────────────────────────────────────
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*68}")
    print(f"  EpigraphyTwin — Upgraded Tamil Inscription Model Trainer")
    print(f"  Backbone : EfficientNet-B3 (224×224)")
    print(f"  Device   : {device}  |  Epochs: {CONFIG['epochs']}  |  Batch: {CONFIG['batch_size']}")
    print(f"  MixUp α={CONFIG['mixup_alpha']}  |  CutMix α={CONFIG['cutmix_alpha']}  |  CutMix p={CONFIG['cutmix_prob']}")
    print(f"{'='*68}\n")

    train_dataset, val_dataset, class_to_idx, sampler = load_split_dataset()
    num_classes = len(class_to_idx)
    print(f"\n  Classes: {num_classes}  |  Train: {len(train_dataset)}  |  Val: {len(val_dataset)}\n")

    train_loader = DataLoader(
        train_dataset, batch_size=CONFIG["batch_size"],
        sampler=sampler, num_workers=0, pin_memory=(device.type == "cuda")
    )
    val_loader = DataLoader(
        val_dataset, batch_size=CONFIG["batch_size"],
        shuffle=False, num_workers=0, pin_memory=(device.type == "cuda")
    )

    model     = build_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=CONFIG["label_smooth"])

    # TWO fixed param groups — all backbone params are registered from the start.
    # Frozen params produce zero gradients so their optimizer state is a no-op;
    # no add_param_group() is needed (which would break OneCycleLR).
    optimizer = optim.AdamW([
        {"params": model.classifier.parameters(), "lr": CONFIG["lr_initial"]},
        {"params": model.features.parameters(),   "lr": CONFIG["lr_backbone"]},
    ], weight_decay=CONFIG["weight_decay"])

    # CosineAnnealingWarmRestarts — robust to frozen/unfrozen transitions.
    # T_0=10: first restart at epoch 10 (right after unfreeze), T_mult=2 doubles period.
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )

    UNFREEZE_EPOCH = CONFIG["epochs"] // 5   # unfreeze backbone at 20% through training

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0

    print(f"  {'Epoch':>7}  {'TrainLoss':>10}  {'TrainAcc':>9}  {'ValLoss':>9}  {'ValAcc':>8}  {'HeadLR':>9}")
    print(f"  {'-'*68}")

    for epoch in range(CONFIG["epochs"]):

        # ── Phase-2 unfreeze ────────────────────────────────────────────────
        # All backbone params are already in the optimizer (group 1).
        # We just enable their gradients — no add_param_group() needed.
        if epoch == UNFREEZE_EPOCH:
            unfreeze_backbone(model, from_block=4)
            # Lower the backbone LR slightly for fine-tuning stability
            optimizer.param_groups[1]["lr"] = CONFIG["lr_backbone"] * 0.5

        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            # Randomly choose CutMix or MixUp per batch
            if random.random() < CONFIG["cutmix_prob"]:
                aug_fn = cutmix_batch
                mixed, la, lb, lam = aug_fn(images, labels, CONFIG["cutmix_alpha"])
            else:
                mixed, la, lb, lam = mixup_batch(images, labels, CONFIG["mixup_alpha"])

            optimizer.zero_grad()
            outputs = model(mixed)
            loss    = mixed_loss(criterion, outputs, la, lb, lam)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])
            optimizer.step()
            scheduler.step(epoch + len(train_loader) / len(train_loader))  # smooth per-step update

            running_loss += loss.item()
            _, predicted  = outputs.max(1)
            total        += labels.size(0)
            correct += (lam * predicted.eq(la).sum().item()
                        + (1.0 - lam) * predicted.eq(lb).sum().item())

        train_loss = running_loss / max(len(train_loader), 1)
        train_acc  = 100.0 * correct / max(total, 1)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        head_lr = optimizer.param_groups[0]["lr"]
        star = " ✓" if val_acc > best_val_acc else ""

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_to_idx":     class_to_idx,
                "num_classes":      num_classes,
                "val_acc":          val_acc,
                "epoch":            epoch + 1,
                "arch":             "efficientnet_b3",
                "head":             "Dropout(0.4)-Linear(512)-SiLU-BN-Dropout(0.3)-Linear(256)-SiLU-Dropout(0.2)-Linear(nc)",
                "img_size":         CONFIG["img_size"],
            }, CONFIG["model_save"])

        phase = "unfreeze" if epoch >= UNFREEZE_EPOCH else "freeze "
        print(
            f"  [{epoch+1:02d}/{CONFIG['epochs']}|{phase}]"
            f"  {train_loss:>10.4f}  {train_acc:>8.1f}%"
            f"  {val_loss:>9.4f}  {val_acc:>7.1f}%"
            f"  {head_lr:>9.2e}{star}"
        )

    # ── Per-class accuracy report ──────────────────────────────────────────────
    print("\n  Per-class Validation Accuracy (best checkpoint):")
    best_ckpt  = torch.load(CONFIG["model_save"], map_location=device, weights_only=False)
    best_model = build_model(num_classes).to(device)
    best_model.load_state_dict(best_ckpt["model_state_dict"])
    per_class    = per_class_accuracy(best_model, val_loader, num_classes, device)
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    for i, acc in enumerate(per_class):
        lbl  = idx_to_class.get(i, str(i))
        bar  = "█" * int(acc / 5) + "░" * (20 - int(acc / 5))
        flag = " ← WEAK (needs more data)" if acc < 70 else ""
        print(f"    Class {lbl:>3}: [{bar}] {acc:5.1f}%{flag}")

    # ── Save metrics ─────────────────────────────────────────────────────────
    with open(CONFIG["metrics_save"], "w") as f:
        json.dump(history, f, indent=2)

    # ── Plot ────────────────────────────────────────────────────────────────
    ep = range(1, CONFIG["epochs"] + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("EpigraphyTwin — EfficientNet-B3 Training History", fontsize=14, fontweight="bold")
    ax1.plot(ep, history["train_loss"], label="Train Loss", color="#f59e0b", lw=2)
    ax1.plot(ep, history["val_loss"],   label="Val Loss",   color="#8b5cf6", lw=2)
    ax1.axvline(x=UNFREEZE_EPOCH, color="green", linestyle="--", alpha=0.5, label="Unfreeze backbone")
    ax1.set_title("Loss"); ax1.set_xlabel("Epoch"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(ep, history["train_acc"], label="Train Acc", color="#f59e0b", lw=2)
    ax2.plot(ep, history["val_acc"],   label="Val Acc",   color="#8b5cf6", lw=2)
    ax2.axvline(x=UNFREEZE_EPOCH, color="green", linestyle="--", alpha=0.5, label="Unfreeze backbone")
    ax2.set_title("Accuracy (%)"); ax2.set_xlabel("Epoch"); ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(CONFIG["plot_save"], dpi=130)
    plt.close()

    print(f"\n{'='*68}")
    print(f"  Training complete!   Best Val Acc : {best_val_acc:.2f}%")
    print(f"  Model   → {CONFIG['model_save']}")
    print(f"  Plot    → {CONFIG['plot_save']}")
    print(f"  Metrics → {CONFIG['metrics_save']}")
    print(f"{'='*68}\n")


if __name__ == "__main__":
    train()
