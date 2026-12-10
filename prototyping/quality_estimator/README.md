# Spatial Quality Estimator

PACE trains separate RGB and IR models to predict an 8 × 8 quality map from each modality. The estimators use frozen CrossFuse encoder features plus four degradation-aware image features (gradient, Laplacian, local variance, and blur residual).

## Training

From the repository root, with the processed dataset and pretrained encoder checkpoints available:

```bash
python prototyping/quality_estimator/train.py
```

For a short local check, the script also accepts `--max-train-samples`, `--max-val-samples`, and `--epochs`. It trains both modalities using weighted MSE and Smooth L1 loss, validates during training, and saves checkpoints under `prototyping/quality_estimator/checkpoints/`.

- `model.py`: main spatial quality estimator.
- `degradation_features.py`: fixed degradation-aware features.
- `train.py`: main training workflow.
- `train_original.py`, `train_256.py`, `train_distilled.py`, and `model_resnet.py`: retained research variants.

See the [root README](../../README.md) for the full PACE pipeline.
