"""
Evaluate a saved chest X-ray binary classifier on the held-out test dataset.

Example (run from your project folder):
    py -3.10 evaluate_model.py

If your paths differ:
    py -3.10 evaluate_model.py --dataset "dataset/Chest X-Ray Images/chest_xray" --model "models/chest_xray_mobilenetv2_improved.keras"

Important:
- The training code includes MobileNetV2 preprocess_input INSIDE the model.
- Therefore, this script passes image pixels in the same 0..255 range used by
  image_dataset_from_directory; do not preprocess them a second time here.
"""

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import tensorflow as tf

try:
    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix,
        classification_report,
    )
except ImportError as exc:
    raise SystemExit(
        "scikit-learn is required. Install it with:\n"
        "py -3.10 -m pip install scikit-learn"
    ) from exc

try:
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
except ImportError as exc:
    raise SystemExit(
        "matplotlib is required. Install it with:\n"
        "py -3.10 -m pip install matplotlib"
    ) from exc


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the saved chest X-ray model.")
    parser.add_argument(
        "--dataset",
        default=None,
        help="Dataset root containing train/, val/ (optional), and test/ folders.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to the saved .keras model file.",
    )
    parser.add_argument(
        "--output",
        default="evaluation_results",
        help="Folder where evaluation outputs will be saved (default: evaluation_results).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def first_existing(candidates):
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.exists():
            return path.resolve()
    return None


def resolve_paths(args):
    script_dir = Path(__file__).resolve().parent
    cwd = Path.cwd()

    dataset = Path(args.dataset).expanduser() if args.dataset else first_existing([
        cwd / "dataset" / "Chest X-Ray Images" / "chest_xray",
        cwd / "Chest X-Ray Images" / "chest_xray",
        cwd.parent / "dataset" / "Chest X-Ray Images" / "chest_xray",
        script_dir / "dataset" / "Chest X-Ray Images" / "chest_xray",
        script_dir.parent / "dataset" / "Chest X-Ray Images" / "chest_xray",
    ])

    model = Path(args.model).expanduser() if args.model else first_existing([
        cwd / "models" / "chest_xray_mobilenetv2_improved.keras",
        cwd / "models" / "chest_xray_mobilenetv2.keras",
        cwd.parent / "models" / "chest_xray_mobilenetv2_improved.keras",
        cwd.parent / "models" / "chest_xray_mobilenetv2.keras",
        script_dir / "models" / "chest_xray_mobilenetv2_improved.keras",
        script_dir / "models" / "chest_xray_mobilenetv2.keras",
        script_dir.parent / "models" / "chest_xray_mobilenetv2_improved.keras",
        script_dir.parent / "models" / "chest_xray_mobilenetv2.keras",
    ])

    if dataset is not None and args.dataset:
        if not dataset.is_absolute():
            dataset = (cwd / dataset).resolve()
    if model is not None and args.model:
        if not model.is_absolute():
            model = (cwd / model).resolve()

    if dataset is None:
        raise SystemExit(
            "Could not find the dataset root. Supply --dataset with the folder "
            "that contains train/ and test/."
        )
    if model is None:
        raise SystemExit(
            "Could not find a saved .keras model. Supply --model with its full path."
        )
    if not (dataset / "test").is_dir():
        raise SystemExit(f"Test folder not found: {dataset / 'test'}")
    if not model.is_file():
        raise SystemExit(f"Model file not found: {model}")

    return dataset, model


def main():
    args = parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        raise SystemExit("--threshold must be between 0 and 1.")

    dataset_root, model_path = resolve_paths(args)
    output_dir = Path(args.output).expanduser()
    if not output_dir.is_absolute():
        output_dir = (Path.cwd() / output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Dataset root: {dataset_root}")
    print(f"Model file:   {model_path}")
    print(f"Test folder:  {dataset_root / 'test'}")
    print("Loading test images...")

    test_ds = tf.keras.utils.image_dataset_from_directory(
        str(dataset_root / "test"),
        image_size=(224, 224),
        batch_size=args.batch_size,
        label_mode="binary",
        shuffle=False,
    )
    class_names = test_ds.class_names
    if len(class_names) != 2:
        raise SystemExit(
            f"Expected exactly 2 classes, found {len(class_names)}: {class_names}"
        )

    print(f"Class order from folder names: {class_names}")
    if class_names[1].upper() != "PNEUMONIA":
        print(
            "WARNING: class index 1 is not named PNEUMONIA. "
            "The script will still use the folder-derived class order."
        )

    print("Loading model...")
    model = tf.keras.models.load_model(str(model_path), compile=False)

    true_labels = []
    for _, labels in test_ds:
        true_labels.extend(np.asarray(labels).reshape(-1).astype(int).tolist())
    y_true = np.asarray(true_labels, dtype=int)

    print("Running predictions...")
    raw_predictions = model.predict(test_ds, verbose=1)
    scores = np.asarray(raw_predictions).reshape(-1)

    if len(scores) != len(y_true):
        raise SystemExit(
            f"Prediction count ({len(scores)}) does not match label count ({len(y_true)})."
        )
    if not np.all(np.isfinite(scores)):
        raise SystemExit("Model returned non-finite prediction values.")
    if np.min(scores) < 0 or np.max(scores) > 1:
        raise SystemExit(
            "Model outputs are not in the expected 0..1 sigmoid range. "
            "Check the model output layer before evaluating."
        )

    y_pred = (scores >= args.threshold).astype(int)
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    recall = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0,
        digits=4,
    )

    metrics_path = output_dir / "metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        writer.writerow(["test_image_count", len(y_true)])
        writer.writerow(["threshold", args.threshold])
        writer.writerow(["accuracy", f"{accuracy:.6f}"])
        writer.writerow(["precision_class_1", f"{precision:.6f}"])
        writer.writerow(["recall_class_1", f"{recall:.6f}"])
        writer.writerow(["f1_score_class_1", f"{f1:.6f}"])
        writer.writerow(["class_0_name", class_names[0]])
        writer.writerow(["class_1_name", class_names[1]])

    predictions_path = output_dir / "test_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "image_path",
            "true_class",
            "predicted_class",
            f"probability_of_{class_names[1]}",
            "correct",
        ])
        image_paths = list(test_ds.file_paths)
        for image_path, actual, predicted, score in zip(
            image_paths, y_true, y_pred, scores
        ):
            writer.writerow([
                os.path.relpath(image_path, dataset_root),
                class_names[int(actual)],
                class_names[int(predicted)],
                f"{float(score):.6f}",
                bool(actual == predicted),
            ])

    report_path = output_dir / "classification_report.txt"
    with report_path.open("w", encoding="utf-8") as file:
        file.write("Chest X-ray model evaluation\n")
        file.write(f"Model: {model_path}\n")
        file.write(f"Dataset: {dataset_root / 'test'}\n")
        file.write(f"Test images: {len(y_true)}\n")
        file.write(f"Class order: {class_names}\n")
        file.write(f"Threshold: {args.threshold}\n\n")
        file.write(f"Accuracy:  {accuracy:.4f}\n")
        file.write(f"Precision (class 1 - {class_names[1]}): {precision:.4f}\n")
        file.write(f"Recall (class 1 - {class_names[1]}):    {recall:.4f}\n")
        file.write(f"F1-score (class 1 - {class_names[1]}):   {f1:.4f}\n\n")
        file.write("Confusion matrix (rows=true, columns=predicted):\n")
        file.write(f"{cm}\n\n")
        file.write(report)
        file.write(
            "\n\nNote: These are test-set metrics for an educational prototype, "
            "not evidence of clinical readiness."
        )

    fig, ax = plt.subplots(figsize=(7, 6))
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    display.plot(ax=ax, values_format="d", colorbar=False)
    ax.set_title(f"Confusion Matrix (threshold={args.threshold:.2f})")
    fig.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("\n=== TEST SET RESULTS ===")
    print(f"Test images: {len(y_true)}")
    print(f"Threshold:   {args.threshold}")
    print(f"Accuracy:    {accuracy:.4f}")
    print(f"Precision:   {precision:.4f}  (class 1: {class_names[1]})")
    print(f"Recall:      {recall:.4f}  (class 1: {class_names[1]})")
    print(f"F1-score:    {f1:.4f}  (class 1: {class_names[1]})")
    print("\nConfusion matrix (rows=true, columns=predicted):")
    print(cm)
    print("\nClassification report:")
    print(report)
    print(f"\nSaved results to: {output_dir}")
    print(f"- {metrics_path.name}")
    print(f"- {predictions_path.name}")
    print(f"- {report_path.name}")
    print(f"- {cm_path.name}")


if __name__ == "__main__":
    main()
