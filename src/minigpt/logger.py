import csv
import os
from typing import Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

class ExperimentLogger:
    def __init__(self, log_dir: str) -> None:
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.csv_path = os.path.join(log_dir, "metrics.csv")
        self.fieldnames = ["step", "train_loss", "val_loss", "learning_rate"]
        self.history: Dict[str, List[float]] = {
            "step": [],
            "train_loss": [],
            "val_loss": [],
            "learning_rate": [],
        }
        self._init_csv()

    def _init_csv(self) -> None:
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.fieldnames)
                writer.writeheader()

    def log(self, step: int, train_loss: float, val_loss: float, lr: float) -> None:
        self.history["step"].append(step)
        self.history["train_loss"].append(train_loss)
        self.history["val_loss"].append(val_loss)
        self.history["learning_rate"].append(lr)

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.fieldnames)
            writer.writerow({
                "step": step,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "learning_rate": lr,
            })

    def plot_curves(self, output_path: Optional[str] = None) -> str:
        if output_path is None:
            output_path = os.path.join(self.log_dir, "training_curves.png")

        steps = self.history["step"]
        train_losses = self.history["train_loss"]
        val_losses = self.history["val_loss"]
        lrs = self.history["learning_rate"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        ax1.plot(steps, train_losses, label="Train Loss", color="royalblue")
        ax1.plot(steps, val_losses, label="Val Loss", color="crimson")
        ax1.set_xlabel("Training Step")
        ax1.set_ylabel("Cross Entropy Loss")
        ax1.set_title("Loss Curves")
        ax1.grid(True, linestyle="--", alpha=0.6)
        ax1.legend()

        ax2.plot(steps, lrs, label="Learning Rate", color="forestgreen")
        ax2.set_xlabel("Training Step")
        ax2.set_ylabel("Learning Rate")
        ax2.set_title("Learning Rate Schedule")
        ax2.grid(True, linestyle="--", alpha=0.6)
        ax2.legend()

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close(fig)
        return output_path
