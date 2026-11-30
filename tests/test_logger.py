import csv
import os
import pytest
from minigpt.logger import ExperimentLogger

def test_logger_csv_and_history(tmp_path):
    log_dir = str(tmp_path / "logs")
    logger = ExperimentLogger(log_dir)

    logger.log(step=10, train_loss=3.5, val_loss=3.4, lr=1e-4)
    logger.log(step=20, train_loss=2.8, val_loss=2.9, lr=2e-4)

    assert len(logger.history["step"]) == 2
    assert logger.history["train_loss"] == [3.5, 2.8]

    csv_path = os.path.join(log_dir, "metrics.csv")
    assert os.path.exists(csv_path)

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 2
        assert float(reader[0]["train_loss"]) == 3.5
        assert float(reader[1]["train_loss"]) == 2.8

def test_logger_plot_generation(tmp_path):
    log_dir = str(tmp_path / "logs")
    logger = ExperimentLogger(log_dir)
    for i in range(1, 6):
        logger.log(step=i * 10, train_loss=4.0 - i * 0.5, val_loss=4.1 - i * 0.4, lr=1e-4 * i)

    plot_file = logger.plot_curves()
    assert os.path.exists(plot_file)
    assert os.path.getsize(plot_file) > 1000
