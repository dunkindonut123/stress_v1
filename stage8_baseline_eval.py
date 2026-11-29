"""Evaluate the saved baseline checkpoint on the held-out test split."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)


EXPECTED_CLASS_NAMES = ["anger", "sadness", "fear", "happiness", "neutrality"]
LABEL_ORDER = list(range(5))


def _checked_path(path, description):
    path = Path(path).expanduser().resolve()
    content_root = Path("/content")
    if path == content_root or content_root in path.parents:
        raise RuntimeError(f"Refusing to read or write under /content: {description}={path}")
    return path


def _load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _write_results_row(results_path, row):
    if results_path.is_file() and results_path.stat().st_size:
        results = pd.read_csv(results_path)
        if "run_id" not in results.columns:
            raise ValueError(f"Existing results CSV has no run_id column: {results_path}")
        results = results.loc[results["run_id"] != "baseline"]
    else:
        results = pd.DataFrame()

    for column in row:
        if column not in results.columns:
            results[column] = pd.NA
    for column in results.columns:
        row.setdefault(column, pd.NA)

    results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
    temporary_path = results_path.with_name(results_path.name + ".tmp")
    results.to_csv(temporary_path, index=False)
    os.replace(temporary_path, results_path)
    return results


def evaluate_baseline(loaders, model, model_config, model_module, device):
    if "test" not in loaders:
        raise RuntimeError("Stage 5 test DataLoader is missing. Re-run Stage 5 in this kernel.")
    if len(loaders["test"].dataset) < 5:
        raise ValueError("The test dataset must contain at least five images.")

    working_dir = _checked_path(Path.cwd(), "notebook working directory")
    project_root = _checked_path(
        os.environ.get("AFFECTNET_PROJECT_ROOT")
        or (working_dir / "AffectNet_Expression_Project"),
        "PROJECT_OUTPUT_ROOT",
    )
    baseline_dir = _checked_path(project_root / "baseline", "baseline directory")
    best_checkpoint = _checked_path(
        baseline_dir / "baseline_best.pt", "best baseline checkpoint"
    )
    confusion_path = _checked_path(
        baseline_dir / "baseline_confusion_matrix.png", "confusion matrix"
    )
    results_path = _checked_path(project_root / "results.csv", "results CSV")
    if not best_checkpoint.is_file():
        raise FileNotFoundError(
            f"Best checkpoint not found: {best_checkpoint}. Complete Stage 7 first."
        )

    class_names = list(model_module.CLASS_NAMES)
    num_classes = model_module.NUM_CLASSES
    if class_names != EXPECTED_CLASS_NAMES or num_classes != 5:
        raise ValueError(
            f"Unexpected current model class order: {class_names}, NUM_CLASSES={num_classes}"
        )

    checkpoint = _load_checkpoint(best_checkpoint)
    required_keys = {
        "model_state",
        "best_epoch",
        "accumulated_training_time",
        "configuration",
    }
    missing_keys = required_keys - set(checkpoint)
    if missing_keys:
        raise ValueError(f"Best checkpoint is missing fields: {sorted(missing_keys)}")

    saved_config = checkpoint["configuration"]
    if saved_config != model_config:
        raise ValueError(
            "Checkpoint configuration differs from the current Stage 7 configuration."
        )
    if (
        saved_config.get("class_names") != class_names
        or saved_config.get("num_classes") != num_classes
    ):
        raise ValueError(
            "Checkpoint class order differs from the current model.py class order."
        )

    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)
    model.eval()

    true_labels = []
    predicted_labels = []
    with torch.inference_mode():
        for images, labels in loaders["test"]:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            predictions = model(images).argmax(dim=1)
            true_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(predictions.cpu().tolist())

    true_labels = np.asarray(true_labels, dtype=np.int64)
    predicted_labels = np.asarray(predicted_labels, dtype=np.int64)
    accuracy = accuracy_score(true_labels, predicted_labels)
    macro_f1 = f1_score(
        true_labels,
        predicted_labels,
        labels=LABEL_ORDER,
        average="macro",
        zero_division=0,
    )
    macro_recall = recall_score(
        true_labels,
        predicted_labels,
        labels=LABEL_ORDER,
        average="macro",
        zero_division=0,
    )

    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test macro F1: {macro_f1:.4f}")
    print(f"Test macro recall: {macro_recall:.4f}")
    print("Classification report (labels 0–4; zero_division=0):")
    print(
        classification_report(
            true_labels,
            predicted_labels,
            labels=LABEL_ORDER,
            target_names=class_names,
            zero_division=0,
            digits=4,
        )
    )

    confusion = confusion_matrix(
        true_labels, predicted_labels, labels=LABEL_ORDER
    )
    figure, axis = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(
        confusion_matrix=confusion,
        display_labels=class_names,
    ).plot(ax=axis, cmap="Blues", values_format="d", colorbar=False)
    axis.set_title("Baseline test confusion matrix")
    figure.tight_layout()
    figure.savefig(confusion_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(figure)

    best_epoch = int(checkpoint["best_epoch"])
    training_time_seconds = float(checkpoint["accumulated_training_time"])
    training_time_minutes = training_time_seconds / 60.0
    total_parameters, trainable_parameters = model_module.count_parameters(model)
    print(f"Best epoch: {best_epoch}")
    print(
        f"Accumulated training time: {training_time_seconds:.1f} seconds "
        f"({training_time_minutes:.2f} minutes)"
    )
    print(
        f"Total parameters: {total_parameters:,}; "
        f"trainable parameters: {trainable_parameters:,}"
    )

    test_dataset = loaders["test"].dataset
    example_batch = torch.stack(
        [test_dataset[index][0] for index in range(5)]
    ).to(device)
    names, probabilities, stress_flags = model_module.predict(model, example_batch)
    print("Predictions for five test images:")
    for index, (name, probs, stress) in enumerate(
        zip(names, probabilities.cpu().tolist(), stress_flags), start=1
    ):
        probability_map = {
            class_name: round(float(probs[class_index]), 4)
            for class_index, class_name in enumerate(class_names)
        }
        print(
            f"Image {index}: predicted={name}, "
            f"probabilities={probability_map}, stress={stress}"
        )

    result = {
        "run_id": "baseline",
        "variable_changed": "none (baseline)",
        "test_accuracy": float(accuracy),
        "test_macro_f1": float(macro_f1),
        "test_macro_recall": float(macro_recall),
        "trainable_params": int(trainable_parameters),
        "training_time_min": float(training_time_minutes),
    }
    if saved_config.get("mixed_precision") is not None:
        result["amp"] = bool(saved_config["mixed_precision"])

    results = _write_results_row(results_path, result)
    print("Baseline results row:")
    print(results.loc[results["run_id"] == "baseline"].to_string(index=False))
    print("Saved outputs:")
    print(f"Confusion matrix: {confusion_path}")
    print(f"Results CSV: {results_path}")
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "macro_recall": macro_recall,
        "best_epoch": best_epoch,
        "training_time_seconds": training_time_seconds,
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "confusion_matrix_path": confusion_path,
        "results_path": results_path,
    }
