import io
import json
import os
import sys
import zipfile

import pytest
import torch
from PIL import Image

import train_model


def image_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (240, 260), "red").save(buffer, format="JPEG")
    return buffer.getvalue()


def test_inference_contract():
    input_tensor = train_model.input_fn(image_bytes(), "image/jpeg")
    assert input_tensor.shape == (1, 3, 224, 224)
    network = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 224 * 224, 2))
    result = train_model.predict_fn(input_tensor, (network, ["breed-a", "breed-b"]))
    assert result["class"] in {"breed-a", "breed-b"}
    assert 0 <= result["probability"] <= 1
    body, content_type = train_model.output_fn(result, "application/json")
    assert json.loads(body) == result
    assert content_type == "application/json"
    with pytest.raises(ValueError):
        train_model.input_fn(image_bytes(), "application/json")
    with pytest.raises(ValueError):
        train_model.output_fn(result, "text/plain")


def test_dataset_split_class_mapping_must_match(tmp_path):
    for split, names in (("train", ["a", "b"]), ("valid", ["a", "c"])):
        for name in names:
            path = tmp_path / split / name
            path.mkdir(parents=True)
            (path / "image.jpg").write_bytes(image_bytes())
    with pytest.raises(ValueError, match="Class directories"):
        train_model.make_loaders(tmp_path / "train", tmp_path / "valid", None, 2)


def test_epoch_metrics_weight_samples_correctly():
    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0], [-1.0]]))
    inputs = torch.tensor([[1.0], [-1.0], [1.0]])
    labels = torch.tensor([0, 1, 1])
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(inputs, labels), batch_size=2)
    criterion = torch.nn.CrossEntropyLoss()
    loss, accuracy = train_model.run_epoch(model, loader, criterion, torch.device("cpu"))
    assert loss == pytest.approx(criterion(model(inputs), labels).item())
    assert accuracy == pytest.approx(2 / 3)


def test_real_archive_image_preprocessing():
    archive = os.environ.get("DOG_IMAGES_ZIP")
    if not archive:
        pytest.skip("Set DOG_IMAGES_ZIP to the supplied archive for this integration check")
    with zipfile.ZipFile(archive) as source:
        name = next(name for name in source.namelist()
                    if name.startswith("dogImages/test/") and name.lower().endswith(".jpg"))
        tensor = train_model.input_fn(source.read(name), "image/jpeg")
    assert tensor.shape == (1, 3, 224, 224)
    assert torch.isfinite(tensor).all()


def test_model_artifact_loads_without_pretrained_download(tmp_path):
    model = train_model.make_model(2, pretrained=False)
    torch.save({"state_dict": model.state_dict(), "classes": ["a", "b"]},
               tmp_path / "model.pth")
    restored, classes = train_model.model_fn(tmp_path)
    assert classes == ["a", "b"]
    assert not restored.training
    assert torch.equal(restored.fc.weight, model.fc.weight)


def test_training_writes_loadable_best_checkpoint(tmp_path, monkeypatch, capsys):
    for split in ("train", "valid", "test"):
        for breed in ("a", "b"):
            directory = tmp_path / split / breed
            directory.mkdir(parents=True)
            (directory / "image.jpg").write_bytes(image_bytes())
    model_dir = tmp_path / "model"
    class TinyNetwork(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.fc = torch.nn.Linear(3, n)

        def forward(self, inputs):
            return self.fc(inputs.mean(dim=(2, 3)))

    monkeypatch.setattr(train_model, "make_model", lambda n, pretrained: TinyNetwork(n))
    monkeypatch.setattr(sys, "argv", [
        "train_model.py", "--train", str(tmp_path / "train"),
        "--validation", str(tmp_path / "valid"), "--test", str(tmp_path / "test"),
        "--model-dir", str(model_dir), "--epochs", "1", "--batch-size", "2",
    ])
    train_model.main()
    checkpoint = torch.load(model_dir / "model.pth", map_location="cpu")
    assert checkpoint["classes"] == ["a", "b"]
    output = capsys.readouterr().out
    assert "validation_loss=" in output
    assert "test_accuracy=" in output
