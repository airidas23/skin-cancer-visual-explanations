from __future__ import annotations

import json
import math
import random
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns
import torch
from captum.attr import IntegratedGradients
from datasets import Image as HFImage
from datasets import load_dataset
from huggingface_hub import hf_hub_download, list_repo_files
from lime import lime_image
from PIL import Image
from skimage.segmentation import mark_boundaries, slic
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")


@dataclass
class ExperimentConfig:
    root: Path
    dataset_id: str = "Anwarkh1/ISIC_2019_Training_Input"
    target_classes: list[str] = field(default_factory=lambda: ["NV", "MEL", "BCC", "BKL", "AK"])
    label_display: dict[str, str] = field(
        default_factory=lambda: {
            "NV": "Melanocitinis nevusas",
            "MEL": "Melanoma",
            "BCC": "Bazaliniu lasteliu karcinoma",
            "BKL": "Gerybine keratoze",
            "AK": "Aktinine keratoze",
        }
    )
    target_per_class: int = 800
    img_size: int = 224
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    batch_size: int | None = None
    num_workers: int = 0
    epochs_model1: int = 50
    epochs_model2: int = 50
    learning_rate: float = 3e-4
    min_learning_rate: float = 1e-6
    weight_decay: float = 1e-4
    patience: int = 10
    lr_scheduler_patience: int = 3
    lr_scheduler_factor: float = 0.5
    label_smoothing: float = 0.05
    small_dropout: float = 0.15
    deep_dropout: float = 0.25
    resume_training: bool = True
    force_retrain: bool = False
    ig_steps: int = 32
    lime_samples: int = 1000
    class_vis_steps: int = 200
    class_vis_lr: float = 0.08
    class_vis_tv_weight: float = 1e-4
    class_vis_l2_weight: float = 1e-5
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)

    def __post_init__(self) -> None:
        self.root = Path(self.root)
        self.data_dir = self.root / "data"
        self.artifacts_dir = self.root / "artifacts"
        self.dataset_examples_dir = self.artifacts_dir / "dataset_examples"
        self.training_curves_dir = self.artifacts_dir / "training_curves"
        self.confusion_dir = self.artifacts_dir / "confusion_matrices"
        self.local_model1_dir = self.artifacts_dir / "local_explanations_model1"
        self.local_model2_dir = self.artifacts_dir / "local_explanations_model2"
        self.class_vis_model1_dir = self.artifacts_dir / "class_visualizations_model1"
        self.class_vis_model2_dir = self.artifacts_dir / "class_visualizations_model2"
        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
        if self.batch_size is None:
            self.batch_size = 32 if self.device.type == "cuda" else 16


def create_config(root: str | Path) -> ExperimentConfig:
    config = ExperimentConfig(root=Path(root))
    ensure_dirs(config)
    set_seed(config.seed)
    return config


def ensure_dirs(config: ExperimentConfig) -> None:
    for path in [
        config.data_dir,
        config.dataset_examples_dir,
        config.training_curves_dir,
        config.confusion_dir,
        config.local_model1_dir,
        config.local_model2_dir,
        config.class_vis_model1_dir,
        config.class_vis_model2_dir,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_json(data: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def normalize_token(value: str) -> str:
    return "".join(ch for ch in str(value).lower() if ch.isalnum())


def canonical_aliases() -> dict[str, str]:
    return {
        "nv": "NV",
        "nevus": "NV",
        "mel": "MEL",
        "melanoma": "MEL",
        "bcc": "BCC",
        "basalcellcarcinoma": "BCC",
        "bkl": "BKL",
        "benignkeratosis": "BKL",
        "benignkeratosislike": "BKL",
        "ak": "AK",
        "akiec": "AK",
        "actinickeratosis": "AK",
        "actinickeratoses": "AK",
    }


def class_to_idx(config: ExperimentConfig) -> dict[str, int]:
    return {name: idx for idx, name in enumerate(config.target_classes)}


def idx_to_class(config: ExperimentConfig) -> dict[int, str]:
    return {idx: name for idx, name in enumerate(config.target_classes)}


def load_raw_dataset(config: ExperimentConfig):
    return load_dataset(config.dataset_id, split="train")


def load_metadata_frame(config: ExperimentConfig) -> pd.DataFrame:
    aliases = canonical_aliases()
    parquet_files = sorted(
        path for path in list_repo_files(config.dataset_id, repo_type="dataset") if path.endswith(".parquet")
    )
    if not parquet_files:
        raise ValueError("Nepavyko rasti parquet failu pasirinktame HF dataset'e.")

    frames: list[pd.DataFrame] = []
    running_index = 0

    for parquet_path in tqdm(parquet_files, desc="Loading metadata parquet files"):
        local_path = hf_hub_download(config.dataset_id, parquet_path, repo_type="dataset")
        table = pq.read_table(local_path, columns=["image", "dx"])
        frame = table.to_pandas()
        frame["hf_index"] = np.arange(running_index, running_index + len(frame))
        running_index += len(frame)
        frames.append(frame)

    metadata_df = pd.concat(frames, ignore_index=True)

    if "dx" in metadata_df.columns:
        metadata_df["class_name"] = metadata_df["dx"].astype(str).str.upper()
    elif "label" in metadata_df.columns:
        raw_dataset = load_raw_dataset(config)
        label_feature = raw_dataset.features["label"]
        label_names = getattr(label_feature, "names", None)
        label_id_to_class: dict[int, str] = {}
        if label_names is not None:
            for idx, name in enumerate(label_names):
                canonical = aliases.get(normalize_token(name))
                if canonical is not None:
                    label_id_to_class[idx] = canonical

        def resolve_label(value: Any) -> str | None:
            if isinstance(value, str):
                canonical = aliases.get(normalize_token(value))
                if canonical is not None:
                    return canonical
                if value.isdigit():
                    return label_id_to_class.get(int(value))
                return None
            if isinstance(value, (int, np.integer)):
                return label_id_to_class.get(int(value))
            return None

        metadata_df["class_name"] = metadata_df["label"].apply(resolve_label)
    else:
        raise ValueError("Dataset neturi nei 'dx', nei 'label' stulpelio, todel klasiu atranka negalima.")

    def extract_image_name(image_field: Any) -> str | None:
        if isinstance(image_field, dict):
            path = image_field.get("path")
            if path:
                return Path(path).stem
        return None

    metadata_df["image_name"] = metadata_df["image"].apply(extract_image_name)
    metadata_df = metadata_df[metadata_df["class_name"].isin(config.target_classes)].copy()
    metadata_df = metadata_df[["hf_index", "class_name", "image_name"]]
    return metadata_df


def load_isic_subset(config: ExperimentConfig) -> dict[str, Any]:
    metadata_df = load_metadata_frame(config)

    class_counts = metadata_df["class_name"].value_counts().reindex(config.target_classes)
    if not (class_counts >= config.target_per_class).all():
        raise ValueError("Kai kurioms klasems mirror dataset'e truksta vaizdu.")

    sampled_df = (
        metadata_df.groupby("class_name", group_keys=False)
        .sample(n=config.target_per_class, random_state=config.seed)
        .reset_index(drop=True)
    )

    train_count = int(config.target_per_class * config.train_ratio)
    val_count = int(config.target_per_class * config.val_ratio)
    test_count = config.target_per_class - train_count - val_count

    train_parts: list[pd.DataFrame] = []
    val_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for class_name in config.target_classes:
        class_part = (
            sampled_df[sampled_df["class_name"] == class_name]
            .sample(frac=1.0, random_state=config.seed)
            .reset_index(drop=True)
        )
        train_parts.append(class_part.iloc[:train_count].copy())
        val_parts.append(class_part.iloc[train_count : train_count + val_count].copy())
        test_parts.append(class_part.iloc[train_count + val_count : train_count + val_count + test_count].copy())

    train_df = pd.concat(train_parts, ignore_index=True)
    val_df = pd.concat(val_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    overlap_train_val = set(train_df["hf_index"]).intersection(val_df["hf_index"])
    overlap_train_test = set(train_df["hf_index"]).intersection(test_df["hf_index"])
    overlap_val_test = set(val_df["hf_index"]).intersection(test_df["hf_index"])
    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise ValueError("Split'ai persidengia, nors neturetu.")

    split_table = pd.concat(
        [
            train_df.assign(split="train"),
            val_df.assign(split="validation"),
            test_df.assign(split="test"),
        ],
        ignore_index=True,
    )
    split_summary = (
        split_table.groupby(["split", "class_name"]).size().unstack(fill_value=0).reindex(columns=config.target_classes)
    )

    sampled_df.to_csv(config.data_dir / "selected_subset_metadata.csv", index=False)
    split_table.to_csv(config.data_dir / "selected_subset_splits.csv", index=False)

    # Backward compatibility for notebook cells that still expect raw_dataset in state.
    raw_dataset = load_raw_dataset(config)

    return {
        "raw_dataset": raw_dataset,
        "metadata_df": metadata_df,
        "sampled_df": sampled_df,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "split_table": split_table,
        "split_summary": split_summary,
        "class_counts": class_counts,
    }


def validate_rgb_images(raw_dataset, frame: pd.DataFrame) -> int:
    rgb_converted = 0
    for idx in tqdm(frame["hf_index"].tolist(), desc="Validating RGB images"):
        image = raw_dataset[int(idx)]["image"]
        if image.mode != "RGB":
            rgb_converted += 1
    return rgb_converted


def save_dataset_artifacts(raw_dataset, sampled_df: pd.DataFrame, split_summary: pd.DataFrame, config: ExperimentConfig) -> None:
    split_summary.plot(kind="bar", figsize=(10, 5))
    plt.title("Subalansuoto subseto split pasiskirstymas pagal klases")
    plt.xlabel("Split")
    plt.ylabel("Vaizdu skaicius")
    plt.tight_layout()
    plt.savefig(config.dataset_examples_dir / "split_distribution.png", dpi=200)
    plt.close()

    example_records: list[dict[str, Any]] = []
    for class_name in config.target_classes:
        example_records.extend(
            sampled_df[sampled_df["class_name"] == class_name].sample(n=3, random_state=config.seed).to_dict("records")
        )

    fig, axes = plt.subplots(len(config.target_classes), 3, figsize=(10, 16))
    for ax, record in zip(axes.flat, example_records):
        image = raw_dataset[int(record["hf_index"])]["image"].convert("RGB")
        ax.imshow(image)
        ax.set_title(f"{record['class_name']}\n{config.label_display[record['class_name']]}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(config.dataset_examples_dir / "dataset_examples_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_transforms(config: ExperimentConfig) -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                config.img_size,
                scale=(0.82, 1.0),
                ratio=(0.95, 1.05),
                interpolation=transforms.InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(12, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.06, hue=0.01),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.15),
            transforms.ToTensor(),
            transforms.Normalize(config.mean, config.std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((config.img_size, config.img_size), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(config.mean, config.std),
        ]
    )
    return train_transform, eval_transform


class SkinCancerSubset(Dataset):
    def __init__(self, base_dataset, frame: pd.DataFrame, transform, class_to_idx_map: dict[str, int]):
        self.base_dataset = base_dataset
        self.frame = frame.reset_index(drop=True).copy()
        self.transform = transform
        self.class_to_idx_map = class_to_idx_map

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index]
        sample = self.base_dataset[int(row["hf_index"])]
        image = sample["image"].convert("RGB")
        return {
            "image": self.transform(image),
            "label": self.class_to_idx_map[row["class_name"]],
            "image_id": int(row["hf_index"]),
            "class_name": row["class_name"],
        }


def build_dataloaders(raw_dataset, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, config: ExperimentConfig):
    train_transform, eval_transform = build_transforms(config)
    class_to_idx_map = class_to_idx(config)

    train_dataset = SkinCancerSubset(raw_dataset, train_df, train_transform, class_to_idx_map)
    val_dataset = SkinCancerSubset(raw_dataset, val_df, eval_transform, class_to_idx_map)
    test_dataset = SkinCancerSubset(raw_dataset, test_df, eval_transform, class_to_idx_map)

    loaders = {
        "train": DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers),
        "validation": DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers),
        "test": DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers),
    }

    return loaders, eval_transform


class ConvBNAct(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels)
        self.conv2 = ConvBNAct(channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        return torch.relu(x + residual)


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.15) -> None:
        super().__init__()
        head_dropout = max(dropout - 0.05, 0.05)
        self.stage1 = nn.Sequential(ConvBNAct(3, 32), ConvBNAct(32, 32), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(ConvBNAct(32, 64), ConvBNAct(64, 64), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(ConvBNAct(64, 128), ConvBNAct(128, 128), nn.MaxPool2d(2))
        self.features = nn.Sequential(self.stage1, self.stage2, self.stage3)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(128, num_classes),
        )
        self.last_conv_layer = self.stage3[1].conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)


class DeepCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float = 0.25) -> None:
        super().__init__()
        head_dropout = max(dropout - 0.05, 0.10)
        self.stem = nn.Sequential(ConvBNAct(3, 64), ConvBNAct(64, 64), nn.MaxPool2d(2))
        self.stage1 = nn.Sequential(ResidualBlock(64), ConvBNAct(64, 128, stride=2))
        self.stage2 = nn.Sequential(ResidualBlock(128), ConvBNAct(128, 256, stride=2))
        self.stage3 = nn.Sequential(ResidualBlock(256), ConvBNAct(256, 256, stride=2))
        self.stage4 = nn.Sequential(ResidualBlock(256))
        self.features = nn.Sequential(self.stem, self.stage1, self.stage2, self.stage3, self.stage4)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(head_dropout),
            nn.Linear(256, num_classes),
        )
        self.last_conv_layer = self.stage4[0].conv2.conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.gap(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device, optimizer=None) -> tuple[float, float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_items = 0
    all_preds: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for batch in tqdm(loader, leave=False):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            preds = logits.argmax(dim=1)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        batch_size = labels.shape[0]
        total_loss += loss.item() * batch_size
        total_items += batch_size
        all_preds.append(preds.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    epoch_loss = total_loss / max(total_items, 1)
    epoch_acc = accuracy_score(y_true, y_pred)
    epoch_macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    return float(epoch_loss), float(epoch_acc), float(epoch_macro_f1)


def train_model(model: nn.Module, model_name: str, train_loader: DataLoader, val_loader: DataLoader, config: ExperimentConfig, epochs: int) -> pd.DataFrame:
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=config.lr_scheduler_factor,
        patience=config.lr_scheduler_patience,
        min_lr=config.min_learning_rate,
    )
    best_val_loss = math.inf
    best_val_macro_f1 = -math.inf
    patience_counter = 0
    checkpoint_path = config.data_dir / f"{model_name}_best.pt"
    resume_checkpoint_path = config.data_dir / f"{model_name}_resume.pt"
    history_path = config.data_dir / f"{model_name}_history.csv"
    history: list[dict[str, float]] = []
    start_epoch = 1

    if config.resume_training and not config.force_retrain and resume_checkpoint_path.exists():
        try:
            resume_payload = torch.load(resume_checkpoint_path, map_location=config.device)
            model.load_state_dict(resume_payload["model_state"])
            optimizer.load_state_dict(resume_payload["optimizer_state"])
            if "scheduler_state" in resume_payload:
                scheduler.load_state_dict(resume_payload["scheduler_state"])
            best_val_loss = float(resume_payload.get("best_val_loss", math.inf))
            best_val_macro_f1 = float(resume_payload.get("best_val_macro_f1", -math.inf))
            patience_counter = int(resume_payload.get("patience_counter", 0))
            history = list(resume_payload.get("history", []))
            start_epoch = int(resume_payload.get("epoch", 0)) + 1
            print(f"Resuming {model_name} from epoch {start_epoch}.")
        except RuntimeError:
            print(f"Ignoring incompatible checkpoint for {model_name}; starting a fresh run.")
            for path in [checkpoint_path, resume_checkpoint_path, history_path]:
                if path.exists():
                    path.unlink()
            history = []
            start_epoch = 1
    elif config.force_retrain:
        for path in [checkpoint_path, resume_checkpoint_path, history_path]:
            if path.exists():
                path.unlink()

    if start_epoch > epochs:
        print(f"{model_name} already trained through epoch {epochs}; loading saved weights.")
        if checkpoint_path.exists():
            model.load_state_dict(torch.load(checkpoint_path, map_location=config.device))
        history_df = pd.DataFrame(history)
        if not history_df.empty:
            history_df.to_csv(history_path, index=False)
        return history_df

    for epoch in range(start_epoch, epochs + 1):
        start = time.time()
        train_loss, train_acc, train_macro_f1 = run_epoch(model, train_loader, criterion, config.device, optimizer=optimizer)
        val_loss, val_acc, val_macro_f1 = run_epoch(model, val_loader, criterion, config.device, optimizer=None)
        scheduler.step(val_macro_f1)
        elapsed = time.time() - start
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc,
            "train_macro_f1": train_macro_f1,
            "val_macro_f1": val_macro_f1,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "seconds": elapsed,
        }
        history.append(row)
        print(row)

        improved = (val_macro_f1 > best_val_macro_f1 + 1e-4) or (
            math.isclose(val_macro_f1, best_val_macro_f1, rel_tol=0.0, abs_tol=1e-4)
            and val_loss < best_val_loss - 1e-4
        )

        if improved:
            best_val_loss = val_loss
            best_val_macro_f1 = val_macro_f1
            patience_counter = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_counter += 1

        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "best_val_macro_f1": best_val_macro_f1,
                "patience_counter": patience_counter,
                "history": history,
            },
            resume_checkpoint_path,
        )

        history_df = pd.DataFrame(history)
        history_df.to_csv(history_path, index=False)

        if checkpoint_path.exists() and patience_counter >= config.patience:
            print(f"Early stopping activated for {model_name} at epoch {epoch}.")
            break

    model.load_state_dict(torch.load(checkpoint_path, map_location=config.device))
    history_df = pd.DataFrame(history)
    history_df.to_csv(history_path, index=False)
    return history_df


def plot_history(history_df: pd.DataFrame, model_name: str, config: ExperimentConfig) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(history_df["epoch"], history_df["train_loss"], label="train loss")
    axes[0, 0].plot(history_df["epoch"], history_df["val_loss"], label="val loss")
    axes[0, 0].set_title(f"{model_name} loss")
    axes[0, 0].set_xlabel("Epocha")
    axes[0, 0].legend()

    axes[0, 1].plot(history_df["epoch"], history_df["train_acc"], label="train acc")
    axes[0, 1].plot(history_df["epoch"], history_df["val_acc"], label="val acc")
    axes[0, 1].set_title(f"{model_name} accuracy")
    axes[0, 1].set_xlabel("Epocha")
    axes[0, 1].legend()

    axes[1, 0].plot(history_df["epoch"], history_df["train_macro_f1"], label="train macro F1")
    axes[1, 0].plot(history_df["epoch"], history_df["val_macro_f1"], label="val macro F1")
    axes[1, 0].set_title(f"{model_name} macro F1")
    axes[1, 0].set_xlabel("Epocha")
    axes[1, 0].legend()

    axes[1, 1].plot(history_df["epoch"], history_df["learning_rate"], label="learning rate")
    axes[1, 1].set_title(f"{model_name} learning rate")
    axes[1, 1].set_xlabel("Epocha")
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(config.training_curves_dir / f"{model_name}_training_curves.png", dpi=200)
    plt.close(fig)


@torch.no_grad()
def evaluate_predictions(model: nn.Module, loader: DataLoader, split_name: str, config: ExperimentConfig) -> pd.DataFrame:
    model.eval()
    idx_to_class_map = idx_to_class(config)
    rows: list[dict[str, Any]] = []

    for batch in tqdm(loader, leave=False):
        images = batch["image"].to(config.device)
        logits = model(images)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        labels = batch["label"].cpu().numpy()
        image_ids = batch["image_id"].cpu().numpy()
        true_names = batch["class_name"]

        for image_id, true_idx, pred_idx, prob_vector, true_name in zip(image_ids, labels, preds, probs, true_names):
            rows.append(
                {
                    "split": split_name,
                    "image_id": int(image_id),
                    "y_true": int(true_idx),
                    "y_pred": int(pred_idx),
                    "true_class": true_name,
                    "pred_class": idx_to_class_map[int(pred_idx)],
                    "confidence": float(prob_vector[int(pred_idx)]),
                    "prob_vector": prob_vector.tolist(),
                }
            )
    return pd.DataFrame(rows)


def save_confusion_matrix(results_df: pd.DataFrame, model_name: str, config: ExperimentConfig) -> None:
    cm = confusion_matrix(results_df["y_true"], results_df["y_pred"], labels=list(range(len(config.target_classes))))
    fig = plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=config.target_classes, yticklabels=config.target_classes)
    plt.title(f"{model_name} confusion matrix")
    plt.xlabel("Prognozuota klase")
    plt.ylabel("Tikroji klase")
    plt.tight_layout()
    plt.savefig(config.confusion_dir / f"{model_name}_confusion_matrix.png", dpi=200)
    plt.close(fig)


def build_metrics_summary(results_by_model: dict[str, pd.DataFrame], config: ExperimentConfig) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for model_name, results_df in results_by_model.items():
        precision, recall, f1, _ = precision_recall_fscore_support(
            results_df["y_true"], results_df["y_pred"], average="macro", zero_division=0
        )
        rows.append(
            {
                "model": model_name,
                "accuracy": accuracy_score(results_df["y_true"], results_df["y_pred"]),
                "macro_precision": precision,
                "macro_recall": recall,
                "macro_f1": f1,
            }
        )
        report = classification_report(
            results_df["y_true"],
            results_df["y_pred"],
            target_names=config.target_classes,
            zero_division=0,
            output_dict=True,
        )
        pd.DataFrame(report).transpose().to_csv(config.data_dir / f"{model_name}_classification_report.csv")

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(config.data_dir / "metrics_summary.csv", index=False)
    return summary_df


def select_explanation_cases(test_results: pd.DataFrame, fallback_results: pd.DataFrame, model_name: str, config: ExperimentConfig) -> pd.DataFrame:
    selected_parts: list[pd.DataFrame] = []

    for class_name in config.target_classes:
        correct = test_results[
            (test_results["true_class"] == class_name) & (test_results["pred_class"] == class_name)
        ].sort_values("confidence", ascending=False)
        if correct.empty:
            raise RuntimeError(f"Nerastas teisingai suklasifikuotas {class_name} pavyzdys modelyje {model_name}.")
        selected_parts.append(correct.head(1).assign(selection_reason="correct_per_class"))

    misclassified = test_results[test_results["true_class"] != test_results["pred_class"]].sort_values(
        "confidence", ascending=False
    )
    if len(misclassified) < 5:
        fallback_errors = fallback_results[fallback_results["true_class"] != fallback_results["pred_class"]].sort_values(
            "confidence", ascending=False
        )
        misclassified = pd.concat([misclassified, fallback_errors], ignore_index=True)

    misclassified = misclassified.drop_duplicates(subset=["image_id"]).head(5).assign(selection_reason="misclassified")
    if len(misclassified) < 5:
        raise RuntimeError(f"Modeliui {model_name} nepavyko surinkti bent 5 klaidingu pavyzdziu.")

    selected = pd.concat(selected_parts + [misclassified], ignore_index=True)
    selected.to_csv(config.data_dir / f"{model_name}_explanation_cases.csv", index=False)
    return selected


def pil_from_image_id(raw_dataset, image_id: int) -> Image.Image:
    return raw_dataset[int(image_id)]["image"].convert("RGB")


def normalize_batch(batch: torch.Tensor, config: ExperimentConfig) -> torch.Tensor:
    mean = torch.tensor(config.mean, device=batch.device).view(1, -1, 1, 1)
    std = torch.tensor(config.std, device=batch.device).view(1, -1, 1, 1)
    return (batch - mean) / std


def tensor_from_pil(image: Image.Image, eval_transform, config: ExperimentConfig) -> torch.Tensor:
    return eval_transform(image).unsqueeze(0).to(config.device)


def model_predict_proba(model: nn.Module, images_np: np.ndarray, eval_transform, config: ExperimentConfig) -> np.ndarray:
    model.eval()
    batch_tensors = []
    for arr in images_np:
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        pil = Image.fromarray(arr).convert("RGB")
        batch_tensors.append(eval_transform(pil))
    batch = torch.stack(batch_tensors).to(config.device)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)
    return probs.cpu().numpy()


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.activations = None
        self.gradients = None
        self.forward_hook = target_layer.register_forward_hook(self._save_activations)
        self.backward_hook = target_layer.register_full_backward_hook(self._save_gradients)

    def _save_activations(self, module, inputs, output) -> None:
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output) -> None:
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor: torch.Tensor, class_idx: int, img_size: int) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        score = logits[:, class_idx].sum()
        score.backward(retain_graph=True)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=(img_size, img_size), mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    def close(self) -> None:
        self.forward_hook.remove()
        self.backward_hook.remove()


def integrated_gradients_map(model: nn.Module, input_tensor: torch.Tensor, class_idx: int, config: ExperimentConfig) -> np.ndarray:
    ig = IntegratedGradients(model)
    baselines = torch.zeros_like(input_tensor).to(config.device)
    attr = ig.attribute(input_tensor, baselines=baselines, target=class_idx, n_steps=config.ig_steps)
    attr = attr.detach().abs().sum(dim=1).squeeze().cpu().numpy()
    return (attr - attr.min()) / (attr.max() - attr.min() + 1e-8)


def lime_visualization(model: nn.Module, image: Image.Image, class_idx: int, eval_transform, config: ExperimentConfig) -> np.ndarray:
    explainer = lime_image.LimeImageExplainer(random_state=config.seed)
    image_np = np.array(image.resize((config.img_size, config.img_size)).convert("RGB"))
    explanation = explainer.explain_instance(
        image_np,
        classifier_fn=lambda arr: model_predict_proba(model, arr, eval_transform, config),
        top_labels=len(config.target_classes),
        hide_color=0,
        num_samples=config.lime_samples,
        segmentation_fn=lambda arr: slic(arr, n_segments=100, compactness=10, sigma=1, start_label=1),
    )
    temp, mask = explanation.get_image_and_mask(class_idx, positive_only=True, num_features=8, hide_rest=False)
    temp = temp.astype(np.float32)
    if temp.max() > 1.0:
        temp = temp / 255.0
    return mark_boundaries(temp, mask)


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, img_size: int, alpha: float = 0.45) -> np.ndarray:
    base = np.array(image.resize((img_size, img_size)).convert("RGB"))
    heat_uint8 = np.uint8(np.clip(heatmap, 0, 1) * 255)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base, 1.0 - alpha, heat_rgb, alpha, 0)


def run_local_explanations(
    model: nn.Module,
    cases_df: pd.DataFrame,
    raw_dataset,
    eval_transform,
    output_dir: Path,
    model_name: str,
    config: ExperimentConfig,
) -> pd.DataFrame:
    model.eval()
    grad_cam = GradCAM(model, model.last_conv_layer)
    summary_rows: list[dict[str, Any]] = []

    try:
        for row in tqdm(cases_df.to_dict("records"), desc=f"Running XAI for {model_name}"):
            image = pil_from_image_id(raw_dataset, int(row["image_id"]))
            input_tensor = tensor_from_pil(image, eval_transform, config)
            class_idx = int(row["y_pred"])
            resized = image.resize((config.img_size, config.img_size))
            pred_prob = model_predict_proba(model, np.expand_dims(np.array(resized), axis=0), eval_transform, config)[0][class_idx]

            grad_map = grad_cam(input_tensor, class_idx, config.img_size)
            ig_map = integrated_gradients_map(model, input_tensor, class_idx, config)
            lime_map = lime_visualization(model, image, class_idx, eval_transform, config)

            fig, axes = plt.subplots(2, 2, figsize=(10, 8))
            axes[0, 0].imshow(resized)
            axes[0, 0].set_title("Originalus vaizdas")
            axes[0, 1].imshow(overlay_heatmap(image, grad_map, config.img_size))
            axes[0, 1].set_title("Grad-CAM")
            axes[1, 0].imshow(overlay_heatmap(image, ig_map, config.img_size))
            axes[1, 0].set_title("Integrated Gradients")
            axes[1, 1].imshow(lime_map)
            axes[1, 1].set_title("LIME")
            for ax in axes.flat:
                ax.axis("off")

            fig.suptitle(
                f"{model_name.upper()} | image_id={row['image_id']} | true={row['true_class']} | pred={row['pred_class']} | p={pred_prob:.3f}",
                fontsize=10,
            )
            plt.tight_layout()
            out_path = output_dir / f"{model_name}_image_{row['image_id']}_true_{row['true_class']}_pred_{row['pred_class']}.png"
            plt.savefig(out_path, dpi=200, bbox_inches="tight")
            plt.close(fig)

            summary_rows.append(
                {
                    "image_id": int(row["image_id"]),
                    "true_class": row["true_class"],
                    "pred_class": row["pred_class"],
                    "selection_reason": row["selection_reason"],
                    "split": row["split"],
                    "probability": float(pred_prob),
                    "artifact_path": str(out_path.relative_to(config.root)),
                }
            )
    finally:
        grad_cam.close()

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_dir / f"{model_name}_local_explanations_summary.csv", index=False)
    return summary_df


def total_variation(image: torch.Tensor) -> torch.Tensor:
    tv_h = torch.mean(torch.abs(image[:, :, 1:, :] - image[:, :, :-1, :]))
    tv_w = torch.mean(torch.abs(image[:, :, :, 1:] - image[:, :, :, :-1]))
    return tv_h + tv_w


def generate_class_visualization(model: nn.Module, class_idx: int, config: ExperimentConfig) -> torch.Tensor:
    model.eval()
    image = torch.rand(1, 3, config.img_size, config.img_size, device=config.device, requires_grad=True)
    optimizer = torch.optim.Adam([image], lr=config.class_vis_lr)

    for _ in tqdm(range(config.class_vis_steps), leave=False):
        optimizer.zero_grad()
        logits = model(normalize_batch(image, config))
        score = logits[0, class_idx]
        loss = -score + config.class_vis_tv_weight * total_variation(image) + config.class_vis_l2_weight * torch.mean(image ** 2)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            image.clamp_(0.0, 1.0)

    return image.detach().cpu().squeeze(0)


def save_class_visualizations(model: nn.Module, model_name: str, output_dir: Path, config: ExperimentConfig) -> None:
    grid_images: list[tuple[str, np.ndarray]] = []
    class_to_idx_map = class_to_idx(config)

    for class_name in config.target_classes:
        vis_tensor = generate_class_visualization(model, class_to_idx_map[class_name], config)
        vis_np = vis_tensor.permute(1, 2, 0).numpy()
        out_path = output_dir / f"{model_name}_{class_name}_class_visualization.png"
        fig = plt.figure(figsize=(3, 3))
        plt.imshow(np.clip(vis_np, 0, 1))
        plt.title(f"{model_name.upper()} - {class_name}")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        grid_images.append((class_name, vis_np))

    fig, axes = plt.subplots(1, len(grid_images), figsize=(16, 3))
    for ax, (class_name, vis_np) in zip(axes, grid_images):
        ax.imshow(np.clip(vis_np, 0, 1))
        ax.set_title(class_name)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / f"{model_name}_class_visualizations_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_experiment_summary(metrics_summary: pd.DataFrame, model1: nn.Module, model2: nn.Module, config: ExperimentConfig) -> dict[str, Any]:
    return {
        "dataset_id": config.dataset_id,
        "target_classes": config.target_classes,
        "target_per_class": config.target_per_class,
        "device": str(config.device),
        "training_setup": {
            "optimizer": "AdamW",
            "learning_rate": config.learning_rate,
            "min_learning_rate": config.min_learning_rate,
            "weight_decay": config.weight_decay,
            "label_smoothing": config.label_smoothing,
            "scheduler": "ReduceLROnPlateau",
            "scheduler_factor": config.lr_scheduler_factor,
            "scheduler_patience": config.lr_scheduler_patience,
            "early_stopping_patience": config.patience,
        },
        "metrics": metrics_summary.to_dict(orient="records"),
        "model1_param_count": count_parameters(model1),
        "model2_param_count": count_parameters(model2),
        "artifacts": {
            "dataset_examples_dir": str(config.dataset_examples_dir.relative_to(config.root)),
            "training_curves_dir": str(config.training_curves_dir.relative_to(config.root)),
            "confusion_dir": str(config.confusion_dir.relative_to(config.root)),
            "local_model1_dir": str(config.local_model1_dir.relative_to(config.root)),
            "local_model2_dir": str(config.local_model2_dir.relative_to(config.root)),
            "class_vis_model1_dir": str(config.class_vis_model1_dir.relative_to(config.root)),
            "class_vis_model2_dir": str(config.class_vis_model2_dir.relative_to(config.root)),
        },
    }
