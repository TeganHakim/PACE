
"""
Train a 256x256 quality estimator using knowledge distillation.

The original-resolution estimator is the frozen teacher.
The 256x256 estimator is the student.

Student loss:
    0.70 * MSE(student, ground_truth)
  + 0.30 * MSE(student, teacher)

Run from the PACE repository root:
    python prototyping/quality_estimator/train_distilled.py --modality ir

RGB:
    python prototyping/quality_estimator/train_distilled.py --modality rgb

This script does not modify train.py or overwrite its checkpoints.
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
QUALITY_ROOT = Path(__file__).resolve().parent
CHECKPOINT_ROOT = QUALITY_ROOT / "checkpoints"
DATASET_ROOT = REPO_ROOT / "processed_dataset"

sys.path.insert(0, str(REPO_ROOT / "prototyping" / "encoder"))

from encoder import load_encoder, extract_features
from model import SpatialQualityEstimator
from degradation_features import degradation_features


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

IMAGE_SIZE = 256
EPOCHS = 40
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

GT_WEIGHT = 0.70
TEACHER_WEIGHT = 0.30

SEED = 42
NUM_WORKERS = 0


# ---------------------------------------------------------
# Utilities
# ---------------------------------------------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(request):
    if request != "auto":
        device = torch.device(request)

        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")

        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable.")

        return device

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def safe_load(path, device):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        return torch.load(path, map_location=device)


def load_checkpoint(path, device):
    if not path.is_file():
        raise FileNotFoundError(
            "Checkpoint not found: {}".format(path)
        )

    checkpoint = safe_load(path, device)

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        return checkpoint["model_state_dict"], checkpoint

    if isinstance(checkpoint, dict):
        return checkpoint, {}

    raise TypeError(
        "Unexpected checkpoint format: {}".format(path)
    )


def extract_quality_features(encoder, image, scale):
    """
    Extract the same 132-channel representation used by
    the quality-estimator training pipeline.
    """
    with torch.no_grad():
        _, deep = extract_features(
            encoder,
            image * 255.0,
        )

        extra = degradation_features(image)

        extra = F.adaptive_avg_pool2d(
            extra,
            deep.shape[-2:],
        )

        extra = extra * scale

        features = torch.cat(
            [deep.float(), extra.float()],
            dim=1,
        )

    return features


def load_grayscale(path, modality):
    """
    Match the original quality-estimator preprocessing:
      RGB: color image converted BGR -> grayscale.
      IR:  grayscale image read directly.
    """
    read_mode = (
        cv2.IMREAD_GRAYSCALE
        if modality == "ir"
        else cv2.IMREAD_COLOR
    )

    image = cv2.imread(str(path), read_mode)

    if image is None:
        raise FileNotFoundError(path)

    if modality == "rgb":
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

    return image.astype(np.float32) / 255.0


# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------

class DistillationDataset(Dataset):
    def __init__(self, modality, split):
        self.modality = modality
        self.split = split

        image_dir = DATASET_ROOT / split / modality
        quality_dir = DATASET_ROOT / split / "quality_maps"

        if not image_dir.exists():
            raise FileNotFoundError(image_dir)

        if not quality_dir.exists():
            raise FileNotFoundError(quality_dir)

        self.samples = []

        for label_path in sorted(
            quality_dir.glob("*_{}.npy".format(modality))
        ):
            sample_id = label_path.stem.removesuffix(
                "_{}".format(modality)
            )

            image_path = image_dir / "{}.jpg".format(sample_id)

            if image_path.is_file():
                self.samples.append(
                    (image_path, label_path)
                )

        if not self.samples:
            raise RuntimeError(
                "No samples found for {}/{}".format(
                    modality,
                    split,
                )
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label_path = self.samples[index]

        # Native-resolution image for the teacher.
        original = load_grayscale(
            image_path,
            self.modality,
        )

        # Resize only the student input.
        resized = cv2.resize(
            original,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA,
        )

        quality = np.load(label_path).astype(np.float32)

        if quality.shape != (8, 8):
            raise ValueError(
                "Invalid quality map: {}".format(label_path)
            )

        original = torch.from_numpy(
            original.copy()
        ).unsqueeze(0)

        resized = torch.from_numpy(
            resized.copy()
        ).unsqueeze(0)

        quality = torch.from_numpy(
            quality.copy()
        ).unsqueeze(0)

        return original, resized, quality


# ---------------------------------------------------------
# Validation
# ---------------------------------------------------------

@torch.no_grad()
def validate(
    student,
    encoder,
    loader,
    device,
    student_scale,
):
    student.eval()
    encoder.eval()

    squared_error = 0.0
    absolute_error = 0.0
    element_count = 0

    category_errors = {
        "clean": 0.0,
        "degraded": 0.0,
        "severe": 0.0,
    }

    category_counts = {
        "clean": 0,
        "degraded": 0,
        "severe": 0,
    }

    for _, resized, targets in loader:
        resized = resized.to(device)
        targets = targets.to(device)

        features = extract_quality_features(
            encoder,
            resized,
            student_scale,
        )

        predictions = student(features)

        difference = predictions - targets

        squared_error += difference.square().sum().item()
        absolute_error += difference.abs().sum().item()
        element_count += targets.numel()

        masks = {
            "clean": targets >= 0.95,
            "degraded": targets < 0.80,
            "severe": targets < 0.50,
        }

        for name, mask in masks.items():
            category_errors[name] += (
                difference.abs()[mask].sum().item()
            )
            category_counts[name] += mask.sum().item()

    metrics = {
        "mse": squared_error / max(element_count, 1),
        "mae": absolute_error / max(element_count, 1),
    }

    for name in category_errors:
        count = category_counts[name]

        metrics[name + "_mae"] = (
            category_errors[name] / count
            if count
            else float("nan")
        )

    return metrics


# ---------------------------------------------------------
# Training
# ---------------------------------------------------------

def train(args):
    modality = args.modality
    device = get_device(args.device)

    set_seed(SEED)

    print("\n" + "=" * 60)
    print("KNOWLEDGE DISTILLATION: {}".format(modality.upper()))
    print("=" * 60)
    print("Device:", device)

    teacher_path = (
        Path(args.teacher_checkpoint)
        if args.teacher_checkpoint
        else CHECKPOINT_ROOT / "quality_{}.pt".format(modality)
    )

    student_path = (
        Path(args.student_checkpoint)
        if args.student_checkpoint
        else CHECKPOINT_ROOT / "quality_{}_256.pt".format(modality)
    )

    output_path = (
        Path(args.output)
        if args.output
        else CHECKPOINT_ROOT
        / "quality_{}_256_distilled.pt".format(modality)
    )

    # -----------------------------------------------------
    # Load teacher checkpoint
    # -----------------------------------------------------

    teacher_state, teacher_metadata = load_checkpoint(
        teacher_path,
        device,
    )

    teacher_scale = float(
        teacher_metadata.get("extra_feature_scale", 10.0)
    )

    teacher_channels = int(
        teacher_metadata.get("in_channels", 132)
    )

    teacher = SpatialQualityEstimator(
        in_channels=teacher_channels
    ).to(device)

    teacher.load_state_dict(
        teacher_state,
        strict=True,
    )

    teacher.eval()
    teacher.requires_grad_(False)

    # -----------------------------------------------------
    # Load student initialization
    # -----------------------------------------------------

    student_state, student_metadata = load_checkpoint(
        student_path,
        device,
    )

    student_scale = float(
        student_metadata.get("extra_feature_scale", 10.0)
    )

    student_channels = int(
        student_metadata.get("in_channels", 132)
    )

    if student_channels != teacher_channels:
        raise ValueError(
            "Teacher/student channel mismatch: {} vs {}".format(
                teacher_channels,
                student_channels,
            )
        )

    student = SpatialQualityEstimator(
        in_channels=student_channels
    ).to(device)

    student.load_state_dict(
        student_state,
        strict=True,
    )

    print("\nTeacher checkpoint:", teacher_path)
    print("Student initialization:", student_path)
    print("Output checkpoint:", output_path)
    print("Teacher feature scale:", teacher_scale)
    print("Student feature scale:", student_scale)

    # -----------------------------------------------------
    # Load frozen CrossFuse encoder
    # -----------------------------------------------------

    encoder = load_encoder(
        modality,
        device,
    )

    encoder.eval()
    encoder.requires_grad_(False)

    # -----------------------------------------------------
    # Datasets
    # -----------------------------------------------------

    train_dataset = DistillationDataset(
        modality,
        "train",
    )

    val_dataset = DistillationDataset(
        modality,
        "val",
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    print("\nTraining samples:", len(train_dataset))
    print("Validation samples:", len(val_dataset))
    print("Epochs:", args.epochs)
    print(
        "Loss: {:.2f} GT + {:.2f} teacher".format(
            GT_WEIGHT,
            TEACHER_WEIGHT,
        )
    )

    # -----------------------------------------------------
    # Optimizer and scheduler
    # -----------------------------------------------------

    optimizer = torch.optim.AdamW(
        student.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=4,
        min_lr=1e-6,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    log_path = output_path.with_suffix(".csv")
    best_val_mse = float("inf")

    with log_path.open("w", newline="") as log_file:
        writer = csv.DictWriter(
            log_file,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_gt_mse",
                "train_teacher_mse",
                "val_mse",
                "val_mae",
                "val_degraded_mae",
                "val_severe_mae",
                "learning_rate",
            ],
        )

        writer.writeheader()

        # -------------------------------------------------
        # Epoch loop
        # -------------------------------------------------

        for epoch in range(1, args.epochs + 1):
            student.train()

            total_loss = 0.0
            total_gt_mse = 0.0
            total_teacher_mse = 0.0

            for batch_index, (
                original,
                resized,
                targets,
            ) in enumerate(train_loader, start=1):

                original = original.to(device)
                resized = resized.to(device)
                targets = targets.to(device)

                # Teacher sees native-resolution input.
                with torch.no_grad():
                    teacher_features = extract_quality_features(
                        encoder,
                        original,
                        teacher_scale,
                    )

                    teacher_predictions = teacher(
                        teacher_features
                    )

                # Student sees only 256x256 input.
                student_features = extract_quality_features(
                    encoder,
                    resized,
                    student_scale,
                )

                student_predictions = student(
                    student_features
                )

                gt_loss = F.mse_loss(
                    student_predictions,
                    targets,
                )

                teacher_loss = F.mse_loss(
                    student_predictions,
                    teacher_predictions,
                )

                loss = (
                    GT_WEIGHT * gt_loss
                    + TEACHER_WEIGHT * teacher_loss
                )

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                total_gt_mse += gt_loss.item()
                total_teacher_mse += teacher_loss.item()

                if batch_index % 100 == 0:
                    print(
                        "  Batch {}/{} | loss {:.5f}".format(
                            batch_index,
                            len(train_loader),
                            loss.item(),
                        )
                    )

            count = max(len(train_loader), 1)

            train_loss = total_loss / count
            train_gt_mse = total_gt_mse / count
            train_teacher_mse = total_teacher_mse / count

            # Validation uses ground truth only.
            val_metrics = validate(
                student,
                encoder,
                val_loader,
                device,
                student_scale,
            )

            scheduler.step(val_metrics["mse"])

            current_lr = optimizer.param_groups[0]["lr"]

            print(
                "\nEpoch {}/{}".format(epoch, args.epochs)
            )
            print("  Train loss:       {:.6f}".format(train_loss))
            print("  Train GT MSE:     {:.6f}".format(train_gt_mse))
            print(
                "  Train teacher MSE:{:.6f}".format(
                    train_teacher_mse
                )
            )
            print("  Val MSE:          {:.6f}".format(val_metrics["mse"]))
            print("  Val MAE:          {:.6f}".format(val_metrics["mae"]))
            print(
                "  Degraded MAE:     {:.6f}".format(
                    val_metrics["degraded_mae"]
                )
            )
            print(
                "  Severe MAE:       {:.6f}".format(
                    val_metrics["severe_mae"]
                )
            )
            print("  Learning rate:    {:.2e}".format(current_lr))

            writer.writerow({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_gt_mse": train_gt_mse,
                "train_teacher_mse": train_teacher_mse,
                "val_mse": val_metrics["mse"],
                "val_mae": val_metrics["mae"],
                "val_degraded_mae": val_metrics["degraded_mae"],
                "val_severe_mae": val_metrics["severe_mae"],
                "learning_rate": current_lr,
            })

            log_file.flush()

            # Select checkpoint using the same primary metric
            # as the baseline: validation MSE against ground truth.
            if val_metrics["mse"] < best_val_mse:
                best_val_mse = val_metrics["mse"]

                torch.save(
                    {
                        "model_state_dict": student.state_dict(),
                        "modality": modality,
                        "in_channels": student_channels,
                        "epoch": epoch,
                        "val_mse": best_val_mse,
                        "val_mae": val_metrics["mae"],
                        "val_degraded_mae": (
                            val_metrics["degraded_mae"]
                        ),
                        "val_severe_mae": (
                            val_metrics["severe_mae"]
                        ),
                        "extra_feature_scale": student_scale,
                        "teacher_checkpoint": str(teacher_path),
                        "student_initialization": str(student_path),
                        "gt_weight": GT_WEIGHT,
                        "teacher_weight": TEACHER_WEIGHT,
                    },
                    output_path,
                )

                print("  Saved new best distilled checkpoint.")

    print("\n" + "=" * 60)
    print("DISTILLATION COMPLETE")
    print("Best validation MSE: {:.6f}".format(best_val_mse))
    print("Checkpoint:", output_path)
    print("Training log:", log_path)
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--modality",
        choices=("rgb", "ir"),
        required=True,
    )

    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "mps", "cpu"),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
    )

    parser.add_argument(
        "--teacher-checkpoint",
        default=None,
    )

    parser.add_argument(
        "--student-checkpoint",
        default=None,
    )

    parser.add_argument(
        "--output",
        default=None,
    )

    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()