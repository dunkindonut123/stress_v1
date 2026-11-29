"""Run E2: compare ordinary shuffled batches against the baseline sampler."""

import copy
import os
import random
import time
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
from torch.utils.data import DataLoader, RandomSampler, WeightedRandomSampler


CLASS_NAMES_EXPECTED = ["anger", "sadness", "fear", "happiness", "neutrality"]
SAMPLER_MULTIPLIERS_EXPECTED = {
    "anger": 1.0,
    "sadness": 1.5,
    "fear": 1.5,
    "happiness": 0.8,
    "neutrality": 1.0,
}


def _safe_path(path, description):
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


def _atomic_save(path, value):
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(value, temporary_path)
    os.replace(temporary_path, path)


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _capture_rng(loaders):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_generators": {
            name: loader.generator.get_state() for name, loader in loaders.items()
        },
    }


def _restore_rng(states, loaders):
    for name, state in states["loader_generators"].items():
        loaders[name].generator.set_state(state)
    random.setstate(states["python"])
    np.random.set_state(states["numpy"])
    torch.set_rng_state(states["torch_cpu"])
    if states["torch_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(states["torch_cuda"])


def _append_metrics(path, row):
    new_row = pd.DataFrame([row])
    if path.is_file():
        previous = pd.read_csv(path)
        if list(previous.columns) != list(new_row.columns):
            raise ValueError(f"Unexpected epoch-log columns in {path}.")
        previous = previous.loc[previous["epoch"] != row["epoch"]]
        new_row = pd.concat([previous, new_row], ignore_index=True)
    new_row = new_row.drop_duplicates("epoch", keep="last").sort_values("epoch")
    temporary_path = path.with_name(path.name + ".tmp")
    new_row.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def _write_results_row(path, row):
    if path.is_file() and path.stat().st_size:
        results = pd.read_csv(path)
        if "run_id" not in results.columns:
            raise ValueError(f"Existing results CSV has no run_id column: {path}")
        results = results.loc[results["run_id"] != "E2"]
    else:
        results = pd.DataFrame()
    for column in row:
        if column not in results.columns:
            results[column] = pd.NA
    for column in results.columns:
        row.setdefault(column, pd.NA)
    results = pd.concat([results, pd.DataFrame([row])], ignore_index=True)
    temporary_path = path.with_name(path.name + ".tmp")
    results.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)
    return results


def _duration(seconds):
    seconds = int(seconds)
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def run_e2(loaders, datasets, loss_class_weights, model_config, model_module, device):
    for name in ("train", "valid", "test"):
        if name not in loaders or name not in datasets:
            raise RuntimeError(
                f"Stage 5 is missing the {name} loader or dataset. Re-run Stage 5."
            )
    if not isinstance(loaders["train"].sampler, WeightedRandomSampler):
        raise TypeError(
            "The Stage 5 baseline train loader must use WeightedRandomSampler."
        )
    if list(model_module.CLASS_NAMES) != CLASS_NAMES_EXPECTED or model_module.NUM_CLASSES != 5:
        raise ValueError("Current model.py class order does not match the baseline classes.")

    working_dir = _safe_path(Path.cwd(), "notebook working directory")
    project_root = _safe_path(
        os.environ.get("AFFECTNET_PROJECT_ROOT")
        or (working_dir / "AffectNet_Expression_Project"),
        "PROJECT_OUTPUT_ROOT",
    )
    baseline_dir = _safe_path(project_root / "baseline", "baseline directory")
    baseline_best_path = _safe_path(
        baseline_dir / "baseline_best.pt", "baseline best checkpoint"
    )
    baseline_last_path = _safe_path(
        baseline_dir / "baseline_last.pt", "baseline last checkpoint"
    )
    if not baseline_best_path.is_file() or not baseline_last_path.is_file():
        raise FileNotFoundError(
            "Baseline best and last checkpoints are required in "
            f"{baseline_dir}. Complete Stage 7 first."
        )

    baseline_checkpoint = _load_checkpoint(baseline_last_path)
    baseline_best_checkpoint = _load_checkpoint(baseline_best_path)
    baseline_config = baseline_checkpoint.get("configuration")
    if baseline_config is None or baseline_best_checkpoint.get("configuration") != baseline_config:
        raise ValueError("Baseline best and last checkpoint configurations do not match.")
    if model_config != baseline_config:
        raise ValueError(
            "The current Stage 7 configuration differs from the saved baseline configuration."
        )

    fixed_settings = {
        "seed": 42,
        "batch_size": 32,
        "input_size": [224, 224],
        "optimizer": "Adam",
        "backbone_lr": 1e-5,
        "head_lr": 2e-4,
        "weight_decay": 1e-4,
        "scheduler": "3-epoch linear warm-up from one-third, then cosine to 0.1x",
        "warmup_epochs": 3,
        "warmup_start_factor": 1.0 / 3.0,
        "minimum_lr_factor": 0.1,
        "max_epochs": 30,
        "early_stopping_patience": 5,
        "gradient_clip_norm": 1.0,
        "mixed_precision": False,
        "loss": "weighted cross-entropy",
        "class_names": CLASS_NAMES_EXPECTED,
        "num_classes": 5,
    }
    mismatched_settings = {
        key: (baseline_config.get(key), expected)
        for key, expected in fixed_settings.items()
        if baseline_config.get(key) != expected
    }
    if mismatched_settings:
        raise ValueError(f"Baseline does not match required fixed settings: {mismatched_settings}")
    if baseline_config.get("sampler_multipliers") != SAMPLER_MULTIPLIERS_EXPECTED:
        raise ValueError("Saved baseline sampler multipliers do not match the Stage 5 settings.")
    if not np.allclose(
        torch.as_tensor(loss_class_weights, dtype=torch.float32).cpu().numpy(),
        np.asarray(baseline_config["loss_class_weights"], dtype=np.float32),
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError("Stage 5 loss class weights differ from the saved baseline configuration.")
    if device.type != baseline_config.get("device_type"):
        raise ValueError(
            f"Current device {device.type!r} differs from baseline device "
            f"{baseline_config.get('device_type')!r}."
        )

    # Normalize sampler details into one variable so the experiment diff has one key.
    transform_signature = repr(datasets["train"].transform)
    baseline_comparison = copy.deepcopy(baseline_config)
    multipliers = baseline_comparison.pop("sampler_multipliers")
    baseline_comparison["training_sampling"] = {
        "method": "WeightedRandomSampler",
        "class_multipliers": multipliers,
    }
    baseline_comparison["training_transform"] = transform_signature

    experiment_config = copy.deepcopy(baseline_comparison)
    experiment_config["training_sampling"] = {
        "method": "ordinary shuffled batches",
        "class_multipliers": None,
    }
    config_diff = {
        key: (baseline_comparison.get(key), experiment_config.get(key))
        for key in sorted(set(baseline_comparison) | set(experiment_config))
        if baseline_comparison.get(key) != experiment_config.get(key)
    }
    print("E2 configuration diff against the saved baseline:")
    for key, (baseline_value, experiment_value) in config_diff.items():
        print(f"  {key}: {baseline_value!r} -> {experiment_value!r}")
    if set(config_diff) != {"training_sampling"}:
        raise AssertionError(
            f"E2 changes settings beyond sampling: {sorted(config_diff)}"
        )

    seed = int(baseline_config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    batch_size = int(baseline_config["batch_size"])
    base_loader = loaders["train"]
    num_workers = int(base_loader.num_workers)
    pin_memory = bool(base_loader.pin_memory)
    persistent_workers = bool(base_loader.persistent_workers and num_workers > 0)

    e2_loaders = {}
    for split_name in ("train", "valid", "test"):
        e2_loaders[split_name] = DataLoader(
            datasets[split_name],
            batch_size=batch_size,
            shuffle=(split_name == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            worker_init_fn=_seed_worker,
            generator=torch.Generator().manual_seed(seed),
        )
    if not isinstance(e2_loaders["train"].sampler, RandomSampler) or isinstance(
        e2_loaders["train"].sampler, WeightedRandomSampler
    ):
        raise AssertionError("E2 train loader did not switch to ordinary shuffled batches.")

    model_path = _safe_path(working_dir / "model.py", "model.py")
    if not model_path.is_file():
        raise FileNotFoundError(f"{model_path} is missing. Run Stage 6 first.")
    model = model_module.ExpressionNet().to(device)
    criterion = torch.nn.CrossEntropyLoss(
        weight=torch.as_tensor(loss_class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.Adam(
        model_module.build_param_groups(
            model,
            backbone_lr=baseline_config["backbone_lr"],
            head_lr=baseline_config["head_lr"],
            weight_decay=baseline_config["weight_decay"],
        )
    )
    max_epochs = int(baseline_config["max_epochs"])
    warmup_epochs = int(baseline_config["warmup_epochs"])
    warmup_start = float(baseline_config["warmup_start_factor"])
    min_lr_factor = float(baseline_config["minimum_lr_factor"])

    def lr_multiplier(epoch_index):
        warmup_end_index = warmup_epochs - 1
        if epoch_index < warmup_end_index:
            return warmup_start + (1.0 - warmup_start) * epoch_index / warmup_end_index
        cosine_steps = max(1, max_epochs - 1 - warmup_end_index)
        progress = min(max((epoch_index - warmup_end_index) / cosine_steps, 0.0), 1.0)
        return min_lr_factor + (1.0 - min_lr_factor) * 0.5 * (
            1.0 + np.cos(np.pi * progress)
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_multiplier)
    use_amp = bool(baseline_config["mixed_precision"])
    if use_amp and device.type != "cuda":
        raise RuntimeError("The baseline enabled AMP, but the current device is not CUDA.")
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    max_grad_norm = float(baseline_config["gradient_clip_norm"])
    patience = int(baseline_config["early_stopping_patience"])

    experiment_dir = _safe_path(project_root / "E2", "E2 output directory")
    experiment_dir.mkdir(parents=True, exist_ok=True)
    best_path = experiment_dir / "E2_best.pt"
    last_path = experiment_dir / "E2_last.pt"
    metrics_path = experiment_dir / "E2_metrics.csv"

    start_epoch = 1
    best_score = float("-inf")
    best_epoch = 0
    early_stopping_counter = 0
    accumulated_training_time = 0.0
    if last_path.is_file():
        checkpoint = _load_checkpoint(last_path)
        if checkpoint.get("configuration") != experiment_config:
            raise ValueError(
                "Saved E2 checkpoint configuration does not match the current E2 configuration."
            )
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        if use_amp:
            scaler.load_state_dict(checkpoint["scaler_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_score = float(checkpoint["best_score"])
        best_epoch = int(checkpoint["best_epoch"])
        early_stopping_counter = int(checkpoint["early_stopping_counter"])
        accumulated_training_time = float(checkpoint["accumulated_training_time"])
        _restore_rng(checkpoint["rng_states"], e2_loaders)
        if metrics_path.is_file():
            saved_metrics = pd.read_csv(metrics_path)
            if "epoch" not in saved_metrics.columns:
                raise ValueError(f"E2 epoch log has no epoch column: {metrics_path}")
            saved_metrics = saved_metrics[saved_metrics["epoch"] <= checkpoint["epoch"]]
            saved_metrics = saved_metrics.drop_duplicates("epoch", keep="last").sort_values("epoch")
            saved_metrics.to_csv(metrics_path, index=False)
        print(f"Resuming E2 from epoch {start_epoch}.")
    elif metrics_path.exists() or best_path.exists():
        raise RuntimeError(
            "E2 logs or best checkpoint exist without a last checkpoint. "
            "Use a fresh output directory or resolve those files before starting."
        )
    else:
        print("Starting E2 from the ImageNet-pretrained model.")

    if start_epoch <= max_epochs:
        if not metrics_path.exists() and last_path.exists():
            raise RuntimeError("E2 resume checkpoint exists but its epoch log is missing.")

    def run_train_epoch():
        model.train()
        total_loss = 0.0
        total_examples = 0
        for images, labels in e2_loaders["train"]:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(images)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            if use_amp:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            batch_count = labels.size(0)
            total_loss += loss.item() * batch_count
            total_examples += batch_count
        return total_loss / total_examples

    @torch.inference_mode()
    def run_validation_epoch():
        model.eval()
        total_loss = 0.0
        total_examples = 0
        correct = 0
        confusion = torch.zeros(25, dtype=torch.int64, device=device)
        for images, labels in e2_loaders["valid"]:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            labels = labels.to(device, non_blocking=(device.type == "cuda"))
            logits = model(images)
            loss = criterion(logits, labels)
            predictions = logits.argmax(dim=1)
            count = labels.size(0)
            total_loss += loss.item() * count
            total_examples += count
            correct += (predictions == labels).sum().item()
            confusion += torch.bincount(
                labels * 5 + predictions, minlength=25
            )
        confusion = confusion.reshape(5, 5)
        class_totals = confusion.sum(dim=1)
        recalls = torch.where(
            class_totals > 0,
            confusion.diag().float() / class_totals.clamp_min(1),
            torch.zeros_like(class_totals, dtype=torch.float32),
        )
        return total_loss / total_examples, correct / total_examples, recalls.mean().item()

    def checkpoint_state(epoch):
        return {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if use_amp else None,
            "epoch": epoch,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "early_stopping_counter": early_stopping_counter,
            "accumulated_training_time": accumulated_training_time,
            "configuration": experiment_config,
            "rng_states": _capture_rng(e2_loaders),
        }

    for epoch in range(start_epoch, max_epochs + 1):
        epoch_started = time.perf_counter()
        used_lrs = [group["lr"] for group in optimizer.param_groups]
        print(f"Starting E2 epoch {epoch}/{max_epochs}...", flush=True)
        train_loss = run_train_epoch()
        valid_loss, valid_accuracy, valid_macro_recall = run_validation_epoch()
        epoch_elapsed = time.perf_counter() - epoch_started
        accumulated_training_time += epoch_elapsed
        improved = valid_macro_recall > best_score
        if improved:
            best_score = valid_macro_recall
            best_epoch = epoch
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1
        scheduler.step()

        _append_metrics(
            metrics_path,
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": valid_loss,
                "validation_accuracy": valid_accuracy,
                "validation_macro_recall": valid_macro_recall,
                "backbone_lr": used_lrs[0],
                "head_lr": used_lrs[1],
                "epoch_elapsed_seconds": epoch_elapsed,
                "accumulated_training_time_seconds": accumulated_training_time,
            },
        )
        state = checkpoint_state(epoch)
        if improved:
            _atomic_save(best_path, state)
        _atomic_save(last_path, state)
        print(
            f"E2 Epoch {epoch:02d}/{max_epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={valid_loss:.4f} | val_accuracy={valid_accuracy:.4f} | "
            f"val_macro_recall={valid_macro_recall:.4f} | "
            f"lr_backbone={used_lrs[0]:.8g} | lr_head={used_lrs[1]:.8g} | "
            f"elapsed={epoch_elapsed:.1f}s"
        )
        if early_stopping_counter >= patience:
            print(f"E2 early stopping after {patience} epochs without improvement.")
            break

    if not best_path.is_file():
        raise FileNotFoundError(f"E2 best checkpoint was not created: {best_path}")
    best_checkpoint = _load_checkpoint(best_path)
    if best_checkpoint.get("configuration") != experiment_config:
        raise ValueError("E2 best checkpoint configuration does not match this run.")
    model.load_state_dict(best_checkpoint["model_state"])
    model.eval()

    y_true = []
    y_pred = []
    with torch.inference_mode():
        for images, labels in e2_loaders["test"]:
            images = images.to(device, non_blocking=(device.type == "cuda"))
            y_pred.extend(model(images).argmax(dim=1).cpu().tolist())
            y_true.extend(labels.cpu().tolist())
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    labels = list(range(5))
    test_accuracy = accuracy_score(y_true, y_pred)
    test_macro_f1 = f1_score(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    test_macro_recall = recall_score(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    print(f"E2 test accuracy: {test_accuracy:.4f}")
    print(f"E2 test macro F1: {test_macro_f1:.4f}")
    print(f"E2 test macro recall: {test_macro_recall:.4f}")
    print("E2 classification report (labels 0–4; zero_division=0):")
    print(
        classification_report(
            y_true, y_pred, labels=labels, target_names=CLASS_NAMES_EXPECTED,
            zero_division=0, digits=4
        )
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    confusion_path = experiment_dir / "E2_confusion_matrix.png"
    figure, axis = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES_EXPECTED).plot(
        ax=axis, cmap="Blues", values_format="d", colorbar=False
    )
    axis.set_title("E2 test confusion matrix")
    figure.tight_layout()
    figure.savefig(confusion_path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(figure)

    best_epoch = int(best_checkpoint["best_epoch"])
    training_time_seconds = float(best_checkpoint["accumulated_training_time"])
    total_parameters, trainable_parameters = model_module.count_parameters(model)
    print(f"E2 best epoch: {best_epoch}")
    print(
        f"E2 accumulated training time: {training_time_seconds:.1f} seconds "
        f"({_duration(training_time_seconds)})"
    )
    print(
        f"Total parameters: {total_parameters:,}; "
        f"trainable parameters: {trainable_parameters:,}"
    )

    example_batch = torch.stack(
        [datasets["test"][index][0] for index in range(5)]
    ).to(device)
    names, probabilities, stress_flags = model_module.predict(model, example_batch)
    print("E2 predictions for five test images:")
    for index, (name, probs, stress) in enumerate(
        zip(names, probabilities.cpu().tolist(), stress_flags), start=1
    ):
        probability_map = {
            class_name: round(float(probs[class_index]), 4)
            for class_index, class_name in enumerate(CLASS_NAMES_EXPECTED)
        }
        print(
            f"Image {index}: predicted={name}, "
            f"probabilities={probability_map}, stress={stress}"
        )

    results_path = _safe_path(project_root / "results.csv", "results CSV")
    result_row = {
        "run_id": "E2",
        "variable_changed": "training sampler: WeightedRandomSampler -> shuffled batches",
        "test_accuracy": float(test_accuracy),
        "test_macro_f1": float(test_macro_f1),
        "test_macro_recall": float(test_macro_recall),
        "trainable_params": int(trainable_parameters),
        "training_time_min": float(training_time_seconds / 60.0),
        "amp": use_amp,
    }
    results = _write_results_row(results_path, result_row)
    print("E2 results row:")
    print(results.loc[results["run_id"] == "E2"].to_string(index=False))
    print("E2 outputs:")
    print(f"Best checkpoint: {best_path}")
    print(f"Last checkpoint: {last_path}")
    print(f"Epoch log: {metrics_path}")
    print(f"Confusion matrix: {confusion_path}")
    print(f"Results CSV: {results_path}")
    return {
        "test_accuracy": test_accuracy,
        "test_macro_f1": test_macro_f1,
        "test_macro_recall": test_macro_recall,
        "best_epoch": best_epoch,
        "training_time_seconds": training_time_seconds,
        "best_checkpoint": best_path,
        "last_checkpoint": last_path,
        "metrics_csv": metrics_path,
        "confusion_matrix": confusion_path,
        "results_csv": results_path,
    }
