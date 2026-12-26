import torch
from torch.utils.data import DataLoader, TensorDataset

from sign_language.training import train


def test_training_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "CHECKPOINT_DIR", tmp_path)
    monkeypatch.setattr(train, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(train, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(train, "EPOCHS", 1)
    torch.set_num_threads(1)
    loader = DataLoader(TensorDataset(torch.randn(4, 4, 12), torch.tensor([0, 1, 0, 1])), batch_size=2)
    args = dict(model_name="lstm", train_loader=loader, validation_loader=loader,
                input_size=12, num_classes=2, label_map={"a": 0, "b": 1})
    train.train_model(**args)
    assert (tmp_path / "lstm_best.pth").exists()
    monkeypatch.setattr(train, "EPOCHS", 2)
    train.train_model(**args, resume=True)
    state = torch.load(tmp_path / "lstm_latest.pth", weights_only=False, map_location="cpu")
    assert state["epoch"] == 2
    assert len(state["history"]) == 2
    (tmp_path / "lstm_latest.pth").write_bytes(b"corrupt")
    monkeypatch.setattr(train, "EPOCHS", 3)
    train.train_model(**args, resume="available")
    recovered = torch.load(tmp_path / "lstm_latest.pth", weights_only=False, map_location="cpu")
    assert recovered["epoch"] == 3
    assert len(recovered["history"]) == 3

    # If an interrupted file replacement left no latest file, recover the prior epoch.
    (tmp_path / "lstm_latest.pth").unlink()
    train.train_model(**args, resume="available")
    restored = torch.load(tmp_path / "lstm_latest.pth", weights_only=False, map_location="cpu")
    assert restored["epoch"] == 3 and restored["history"][:2] == recovered["history"][:2]
