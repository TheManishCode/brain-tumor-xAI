"""Loading a checkpoint must never run code from the file.

The weights are distributed as .pth pickles, so anyone who can swap a file in
models/ would otherwise get code execution inside the API process.
"""

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from server.classifier import TumorClassifier, load_checkpoint


def test_checkpoint_with_numpy_metadata_loads(tmp_path):
    path = tmp_path / "best_resnet50.pth"
    torch.save(
        {"model_state": {"w": torch.zeros(2)}, "val_acc": np.float64(0.91)},
        path,
    )

    checkpoint = load_checkpoint(path, torch.device("cpu"))

    assert list(checkpoint["model_state"]) == ["w"]
    assert float(checkpoint["val_acc"]) == pytest.approx(0.91)


def test_checkpoint_without_model_state_is_rejected(tmp_path):
    path = tmp_path / "best_resnet50.pth"
    torch.save({"epoch": 3}, path)

    with pytest.raises(ValueError, match="model_state"):
        load_checkpoint(path, torch.device("cpu"))


def test_pickle_payload_is_refused_not_executed(tmp_path):
    marker = tmp_path / "executed"

    class Payload:
        def __reduce__(self):
            return (os.system, (f"touch {marker}",))

    torch.save({"model_state": Payload()}, tmp_path / "best_resnet50.pth")

    classifier = TumorClassifier(models_dir=str(tmp_path))

    assert classifier.is_ready is False
    assert "resnet50" in classifier.load_errors
    assert not marker.exists(), "checkpoint payload was executed"


def _weights_present() -> bool:
    path = Path("models/best_resnet50.pth")
    return path.exists() and path.stat().st_size > 1_000_000


@pytest.mark.skipif(
    not _weights_present(),
    reason="checkpoints not fetched; run git lfs pull",
)
def test_shipped_checkpoint_loads_weights_only():
    checkpoint = load_checkpoint(Path("models/best_resnet50.pth"), torch.device("cpu"))

    assert "model_state" in checkpoint
    assert len(checkpoint["model_state"]) > 100
