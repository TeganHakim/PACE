"""
Train RGB and IR spatial quality estimators.

For each batch:
    1. Load each grayscale image at its original resolution.
    2. Resize a copy to 384x384 for the CrossFuse encoder.
    3. Compute four degradation-aware maps from the original image.
    4. Pool degradation maps to the encoder feature resolution.
    5. Concatenate 128 encoder + 4 degradation channels.
    6. Train the spatial quality estimator.

Improvements:
    - AdamW optimizer
    - Weighted MSE + Smooth L1 loss
    - Degradation-aware image sampling
    - Separate validation metrics by quality category
    - ReduceLROnPlateau scheduler
    - Early stopping
    - Best checkpoint selection using overall and degraded-region MAE

Run from PACE repository root:
    python prototyping/quality_estimator/train.py
"""

from pathlib import Path
import random
import sys
import argparse

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler,
)

# ---------------------------------------------------------
# Paths and imports
# ---------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
QUALITY_ROOT = Path(__file__).resolve().parent

sys.path.insert(0, str(REPO_ROOT / "prototyping" / "encoder"))

from encoder import (
    load_encoder,
    extract_features as extract_crossfuse_features,
)

from model import SpatialQualityEstimator
from degradation_features import degradation_features

DATASET_ROOT = REPO_ROOT / "processed_dataset"
CHECKPOINT_ROOT = QUALITY_ROOT / "checkpoints"


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

MODALITIES = ("rgb", "ir")

EPOCHS = 60
BATCH_SIZE = 8

LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 1e-6
WEIGHT_DECAY = 1e-4

LR_PATIENCE = 5
LR_FACTOR = 0.5

EARLY_STOPPING_PATIENCE = 12

RANDOM_SEED = 42

LOSS_WEIGHT_STRENGTH = 4.0
SMOOTH_L1_WEIGHT = 0.25
SMOOTH_L1_BETA = 0.1

EXTRA_FEATURE_SCALE = 10.0

# Checkpoint selection:
# Lower score is better.
DEGRADED_METRIC_WEIGHT = 0.5
SEVERE_METRIC_WEIGHT = 0.5

# None = use all available images.
MAX_TRAIN_SAMPLES = None
MAX_VAL_SAMPLES = None

# Data loading
NUM_WORKERS = 0


# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------


class QualityImageDataset(Dataset):
    """
    Load grayscale images and corresponding quality maps.

    Images:
        processed_dataset/{split}/{modality}/{id}.jpg

    Labels:
        processed_dataset/{split}/quality_maps/
            {id}_{modality}.npy

    Returns:
        original_image: [1, H, W], float32 in [0, 1]
        resized_image:  [1, 384, 384], float32 in [0, 1]
        quality:        [1, 8, 8], float32
    """

    def __init__(self, modality, split, max_samples=None):
        self.modality = modality
        self.split = split

        image_dir = DATASET_ROOT / split / modality
        quality_dir = DATASET_ROOT / split / "quality_maps"

        if not image_dir.exists():
            raise FileNotFoundError(image_dir)

        if not quality_dir.exists():
            raise FileNotFoundError(quality_dir)

        self.samples = []

        for label_path in sorted(quality_dir.glob("*_{}.npy".format(modality))):
            suffix = "_{}.npy".format(modality)

            sample_id = label_path.name[: -len(suffix)]
            image_path = image_dir / "{}.jpg".format(sample_id)

            if not image_path.exists():
                continue

            quality = np.load(label_path)

            if quality.shape != (8, 8):
                raise ValueError("Unexpected quality map shape: {}".format(label_path))

            self.samples.append((image_path, label_path))

        if max_samples is not None:
            self.samples = self.samples[:max_samples]

        if not self.samples:
            raise ValueError("No paired samples for {}/{}".format(modality, split))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label_path = self.samples[index]

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE,
        )

        if image is None:
            raise FileNotFoundError(image_path)

        # Preserve the original image for degradation-feature extraction.
        original_image = torch.from_numpy(image.astype(np.float32) / 255.0).unsqueeze(0)

        # Only the encoder input is resized to 384x384.
        resized_image = cv2.resize(
            image,
            (384, 384),
            interpolation=cv2.INTER_AREA,
        )
        resized_image = torch.from_numpy(
            resized_image.astype(np.float32) / 255.0
        ).unsqueeze(0)

        quality = torch.from_numpy(np.load(label_path).astype(np.float32)).unsqueeze(0)

        return original_image, resized_image, quality


def quality_collate_fn(batch):
    """Collate variable-sized originals while batching resized inputs."""
    original_images, resized_images, qualities = zip(*batch)

    return (
        list(original_images),
        torch.stack(resized_images, dim=0),
        torch.stack(qualities, dim=0),
    )


# ---------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------


def extract_quality_features(encoder, resized_images, original_images):
    """
    Combine resized-image encoder features with original-image degradation maps.

    Args:
        encoder: frozen CrossFuse encoder
        resized_images: [B, 1, 384, 384], values in [0, 1]
        original_images: list of [1, H_i, W_i] tensors, values in [0, 1]

    Returns:
        [B, 132, H, W]
    """

    with torch.no_grad():
        # CrossFuse sees only the resized 384x384 images.
        _, deep = extract_crossfuse_features(
            encoder,
            resized_images * 255.0,
        )

        # Compute degradation descriptors before any image resizing.
        # Process each original separately so differing source dimensions
        # do not prevent batching.
        original_degradation = []
        for original_image in original_images:
            original_image = original_image.unsqueeze(0)
            extra_i = degradation_features(original_image)
            extra_i = F.adaptive_avg_pool2d(
                extra_i,
                deep.shape[-2:],
            )
            original_degradation.append(extra_i)

        extra = torch.cat(original_degradation, dim=0)
        extra = extra * EXTRA_FEATURE_SCALE

        features = torch.cat(
            [deep.float(), extra.float()],
            dim=1,
        )

    return features


# ---------------------------------------------------------
# Loss
# ---------------------------------------------------------


def quality_loss(predictions, targets):
    """
    Weighted MSE combined with weighted Smooth L1.

    Lower-quality patches receive larger loss weights.
    """

    weights = 1.0 + LOSS_WEIGHT_STRENGTH * (1.0 - targets)

    squared_error = (predictions - targets) ** 2

    mse = (weights * squared_error).sum() / weights.sum()

    smooth_l1 = F.smooth_l1_loss(
        predictions,
        targets,
        reduction="none",
        beta=SMOOTH_L1_BETA,
    )

    smooth_l1 = (weights * smooth_l1).sum() / weights.sum()

    return (1.0 - SMOOTH_L1_WEIGHT) * mse + SMOOTH_L1_WEIGHT * smooth_l1


# ---------------------------------------------------------
# Utilities
# ---------------------------------------------------------


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_balanced_sampler(dataset):
    """
    Give greater sampling weight to images containing
    more degraded and severely degraded patches.
    """

    sample_weights = []

    total_degraded = 0.0
    total_severe = 0.0

    for _, label_path in dataset.samples:
        quality = np.load(label_path)

        degraded_fraction = np.mean(quality < 0.8)
        severe_fraction = np.mean(quality < 0.5)

        weight = 1.0 + 2.0 * degraded_fraction + 3.0 * severe_fraction

        sample_weights.append(weight)

        total_degraded += degraded_fraction
        total_severe += severe_fraction

    count = len(dataset)

    print("Average degraded patch fraction: {:.3f}".format(total_degraded / count))
    print("Average severe patch fraction:   {:.3f}".format(total_severe / count))

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    return WeightedRandomSampler(
        weights=torch.as_tensor(
            sample_weights,
            dtype=torch.double,
        ),
        num_samples=len(dataset),
        replacement=True,
        generator=generator,
    )


def get_category_masks(targets):
    """
    Mutually exclusive patch-quality categories.
    """

    return {
        "clean": targets >= 0.95,
        "slightly_degraded": ((targets >= 0.8) & (targets < 0.95)),
        "degraded": ((targets >= 0.5) & (targets < 0.8)),
        "severe": targets < 0.5,
    }


# ---------------------------------------------------------
# Training / validation
# ---------------------------------------------------------


def run_epoch(
    model,
    encoder,
    loader,
    device,
    optimizer=None,
):
    training = optimizer is not None

    model.train(training)
    encoder.eval()

    total_loss = 0.0
    total_weighted_error = 0.0
    total_weight = 0.0

    total_squared_error = 0.0
    total_absolute_error = 0.0
    total_elements = 0

    categories = (
        "clean",
        "slightly_degraded",
        "degraded",
        "severe",
    )

    category_error = {category: 0.0 for category in categories}

    category_count = {category: 0 for category in categories}

    context = torch.enable_grad() if training else torch.no_grad()

    with context:
        for original_images, resized_images, targets in loader:
            # Original images may have different dimensions, so they remain
            # a list. The resized encoder inputs and labels are batched.
            original_images = [
                image.to(device, non_blocking=True) for image in original_images
            ]

            resized_images = resized_images.to(
                device,
                non_blocking=True,
            )

            targets = targets.to(
                device,
                non_blocking=True,
            )

            # Encoder uses resized images; degradation descriptors use originals.
            features = extract_quality_features(
                encoder,
                resized_images,
                original_images,
            )

            predictions = model(features)

            loss = quality_loss(
                predictions,
                targets,
            )

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                weights = 1.0 + LOSS_WEIGHT_STRENGTH * (1.0 - targets)

                squared_error = (predictions - targets) ** 2

                absolute_error = (predictions - targets).abs()

                total_loss += loss.item() * resized_images.size(0)

                total_weighted_error += (weights * squared_error).sum().item()

                total_weight += weights.sum().item()

                total_squared_error += squared_error.sum().item()

                total_absolute_error += absolute_error.sum().item()

                total_elements += targets.numel()

                masks = get_category_masks(targets)

                for category, mask in masks.items():
                    category_error[category] += absolute_error[mask].sum().item()

                    category_count[category] += mask.sum().item()

    metrics = {
        "loss": total_loss / len(loader.dataset),
        "weighted_mse": (total_weighted_error / max(total_weight, 1.0)),
        "mse": (total_squared_error / max(total_elements, 1)),
        "mae": (total_absolute_error / max(total_elements, 1)),
    }

    for category in categories:
        count = category_count[category]

        metrics["{}_mae".format(category)] = (
            category_error[category] / count if count > 0 else float("nan")
        )

        metrics["{}_count".format(category)] = count

    return metrics


# ---------------------------------------------------------
# Checkpoint selection
# ---------------------------------------------------------


def calculate_validation_score(metrics):
    """
    Select checkpoints using overall and degraded-region MAE.

    Lower is better.
    """

    degraded_mae = metrics["degraded_mae"]
    severe_mae = metrics["severe_mae"]

    if np.isnan(degraded_mae):
        degraded_mae = metrics["mae"]

    if np.isnan(severe_mae):
        severe_mae = metrics["mae"]

    return (
        metrics["mae"]
        + DEGRADED_METRIC_WEIGHT * degraded_mae
        + SEVERE_METRIC_WEIGHT * severe_mae
    )


# ---------------------------------------------------------
# Train one modality
# ---------------------------------------------------------


def train_modality(modality, device):
    print("\n" + "=" * 60)
    print("Training {} quality estimator".format(modality.upper()))
    print("=" * 60)

    train_dataset = QualityImageDataset(
        modality,
        "train",
        MAX_TRAIN_SAMPLES,
    )

    val_dataset = QualityImageDataset(
        modality,
        "val",
        MAX_VAL_SAMPLES,
    )

    sampler = create_balanced_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        collate_fn=quality_collate_fn,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        collate_fn=quality_collate_fn,
    )

    # Load frozen pretrained CrossFuse encoder.
    encoder = load_encoder(modality, device)
    encoder.eval()

    for parameter in encoder.parameters():
        parameter.requires_grad_(False)

    # Determine input channels dynamically.
    sample_original, sample_resized, _ = train_dataset[0]

    with torch.no_grad():
        sample_features = extract_quality_features(
            encoder,
            sample_resized.unsqueeze(0).to(device),
            [sample_original.to(device)],
        )

    in_channels = sample_features.shape[1]

    model = SpatialQualityEstimator(in_channels=in_channels).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LR_FACTOR,
        patience=LR_PATIENCE,
        min_lr=MIN_LEARNING_RATE,
    )

    CHECKPOINT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = CHECKPOINT_ROOT / "quality_{}_384_original_degradation.pt".format(
        modality
    )

    best_val_score = float("inf")
    epochs_without_improvement = 0

    print("Train samples:  {:,}".format(len(train_dataset)))
    print("Val samples:    {:,}".format(len(val_dataset)))
    print("Input channels: {}".format(in_channels))
    print("Device:         {}".format(device))
    print("Initial LR:     {:.2e}".format(LEARNING_RATE))
    print("Epochs:         {}".format(EPOCHS))

    for epoch in range(1, EPOCHS + 1):
        train_metrics = run_epoch(
            model,
            encoder,
            train_loader,
            device,
            optimizer=optimizer,
        )

        val_metrics = run_epoch(
            model,
            encoder,
            val_loader,
            device,
        )

        scheduler.step(val_metrics["mse"])

        current_lr = optimizer.param_groups[0]["lr"]

        val_score = calculate_validation_score(val_metrics)

        print("\nEpoch {}/{}".format(epoch, EPOCHS))

        print(
            "LR: {:.2e} | "
            "Train Loss: {:.5f} | "
            "Train MAE: {:.5f}".format(
                current_lr,
                train_metrics["loss"],
                train_metrics["mae"],
            )
        )

        print(
            "Val MSE: {:.5f} | "
            "Val MAE: {:.5f} | "
            "Val Score: {:.5f}".format(
                val_metrics["mse"],
                val_metrics["mae"],
                val_score,
            )
        )

        print(
            "Clean MAE: {:.5f} | "
            "Slightly Degraded MAE: {:.5f}".format(
                val_metrics["clean_mae"],
                val_metrics["slightly_degraded_mae"],
            )
        )

        print(
            "Degraded MAE: {:.5f} | "
            "Severe MAE: {:.5f}".format(
                val_metrics["degraded_mae"],
                val_metrics["severe_mae"],
            )
        )

        # Save best checkpoint.
        if val_score < best_val_score:
            best_val_score = val_score
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "modality": modality,
                    "in_channels": in_channels,
                    "epoch": epoch,
                    "val_score": best_val_score,
                    "val_mse": val_metrics["mse"],
                    "val_mae": val_metrics["mae"],
                    "val_clean_mae": (val_metrics["clean_mae"]),
                    "val_slightly_degraded_mae": (val_metrics["slightly_degraded_mae"]),
                    "val_degraded_mae": (val_metrics["degraded_mae"]),
                    "val_severe_mae": (val_metrics["severe_mae"]),
                    "loss_weight_strength": (LOSS_WEIGHT_STRENGTH),
                    "smooth_l1_weight": (SMOOTH_L1_WEIGHT),
                    "extra_feature_scale": (EXTRA_FEATURE_SCALE),
                    "learning_rate": current_lr,
                },
                checkpoint_path,
            )

            print(
                "Saved new best checkpoint "
                "(validation score: {:.5f})".format(best_val_score)
            )

        else:
            epochs_without_improvement += 1

            print(
                "No improvement: {}/{}".format(
                    epochs_without_improvement,
                    EARLY_STOPPING_PATIENCE,
                )
            )

        # Early stopping.
        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print("\nEarly stopping after {} epochs.".format(epoch))
            break

    print("\n" + "-" * 50)
    print("{} training complete.".format(modality.upper()))
    print("Best validation score: {:.5f}".format(best_val_score))
    print("Checkpoint: {}".format(checkpoint_path))
    print("-" * 50)

    del encoder
    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------


def main():
    global MAX_TRAIN_SAMPLES
    global MAX_VAL_SAMPLES
    global EPOCHS

    parser = argparse.ArgumentParser(description="Train RGB and IR quality estimators.")

    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Maximum training images per modality.",
    )

    parser.add_argument(
        "--max-val-samples",
        type=int,
        default=None,
        help="Maximum validation images per modality.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Maximum number of training epochs.",
    )

    args = parser.parse_args()

    MAX_TRAIN_SAMPLES = args.max_train_samples
    MAX_VAL_SAMPLES = args.max_val_samples
    EPOCHS = args.epochs

    set_seed(RANDOM_SEED)

    device = get_device()

    print("=" * 60)
    print("PACE QUALITY ESTIMATOR TRAINING")
    print("=" * 60)
    print("Device: {}".format(device))
    print("Dataset: {}".format(DATASET_ROOT))
    print("Checkpoints: {}".format(CHECKPOINT_ROOT))

    for modality in MODALITIES:
        train_modality(modality, device)

    print("\nQuality estimator training complete.")


if __name__ == "__main__":
    main()
