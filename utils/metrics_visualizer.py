import os
import json
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support

class MetricsVisualizer:
    """Class to compute, display, and save evaluation metrics and plots."""

    def __init__(self, output_dir: str):
        self.output_dir = os.path.abspath(output_dir)
        os.makedirs(self.output_dir, exist_ok=True)

    def plot_training_history(self, history: Dict[str, Any], save_filename: str = "training_curves.png"):
        """Plots and saves Loss and Accuracy training/validation curves."""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Accuracy Curve
        if "accuracy" in history and "val_accuracy" in history:
            axes[0].plot(history["accuracy"], label="Train Accuracy", linewidth=2)
            axes[0].plot(history["val_accuracy"], label="Val Accuracy", linewidth=2, linestyle="--")
            axes[0].set_title("Model Accuracy Over Epochs", fontsize=14, fontweight="bold")
            axes[0].set_xlabel("Epoch", fontsize=12)
            axes[0].set_ylabel("Accuracy", fontsize=12)
            axes[0].legend(fontsize=11)
            axes[0].grid(True, alpha=0.3)

        # Loss Curve
        if "loss" in history and "val_loss" in history:
            axes[1].plot(history["loss"], label="Train Loss", linewidth=2)
            axes[1].plot(history["val_loss"], label="Val Loss", linewidth=2, linestyle="--")
            axes[1].set_title("Model Loss Over Epochs", fontsize=14, fontweight="bold")
            axes[1].set_xlabel("Epoch", fontsize=12)
            axes[1].set_ylabel("Loss", fontsize=12)
            axes[1].legend(fontsize=11)
            axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        save_path = os.path.join(self.output_dir, save_filename)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Training curves saved to: {save_path}")

    def plot_confusion_matrix(
        self, y_true: np.ndarray, y_pred: np.ndarray, classes: List[str], save_filename: str = "confusion_matrix.png"
    ):
        """Generates and saves a confusion matrix heatmap."""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(max(12, len(classes) * 0.4), max(10, len(classes) * 0.35)))
        sns.heatmap(
            cm,
            annot=len(classes) <= 20,
            fmt="d",
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
        )
        plt.title("Confusion Matrix", fontsize=16, fontweight="bold")
        plt.xlabel("Predicted Label", fontsize=12)
        plt.ylabel("True Label", fontsize=12)
        plt.xticks(rotation=45, ha="right", fontsize=8)
        plt.yticks(rotation=0, fontsize=8)
        plt.tight_layout()

        save_path = os.path.join(self.output_dir, save_filename)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Confusion matrix saved to: {save_path}")

    def generate_classification_report(
        self, y_true: np.ndarray, y_pred: np.ndarray, classes: List[str], save_filename: str = "classification_report.json"
    ) -> Dict[str, Any]:
        """Computes Precision, Recall, F1 Score, and saves JSON report."""
        report_dict = classification_report(
            y_true, y_pred, target_names=classes, output_dict=True, zero_division=0
        )
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)

        summary = {
            "weighted_precision": float(precision),
            "weighted_recall": float(recall),
            "weighted_f1": float(f1),
            "macro_precision": float(macro_p),
            "macro_recall": float(macro_r),
            "macro_f1": float(macro_f1),
            "detailed_report": report_dict,
        }

        save_path = os.path.join(self.output_dir, save_filename)
        with open(save_path, "w") as f:
            json.dump(summary, f, indent=4)

        print(f"\n--- EVALUATION SUMMARY ---")
        print(f"Weighted Precision : {precision:.4f}")
        print(f"Weighted Recall    : {recall:.4f}")
        print(f"Weighted F1 Score  : {f1:.4f}")
        print(f"Classification Report saved to: {save_path}\n")

        return summary
