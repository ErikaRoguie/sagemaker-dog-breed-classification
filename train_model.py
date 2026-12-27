"""Transfer learning and SageMaker inference for the Udacity dog dataset."""
import argparse
import io
import json
import os
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def image_transform(training=False):
    spatial = ([transforms.RandomResizedCrop(224), transforms.RandomHorizontalFlip()]
               if training else [transforms.Resize(256), transforms.CenterCrop(224)])
    return transforms.Compose(spatial + [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def make_model(num_classes, pretrained):
    model = models.resnet18(pretrained=pretrained)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def make_loaders(train_dir, validation_dir, test_dir, batch_size):
    train = datasets.ImageFolder(train_dir, image_transform(True))
    validation = datasets.ImageFolder(validation_dir, image_transform())
    splits = [train, validation]
    if test_dir:
        splits.append(datasets.ImageFolder(test_dir, image_transform()))
    if any(split.class_to_idx != train.class_to_idx for split in splits[1:]):
        raise ValueError("Class directories must match across all dataset splits.")
    return train.classes, [
        DataLoader(split, batch_size=batch_size, shuffle=index == 0, num_workers=0)
        for index, split in enumerate(splits)
    ]


def run_epoch(model, loader, criterion, device, optimizer=None, hook=None):
    training = optimizer is not None
    model.train(training)
    # Keep frozen batch-normalization statistics fixed during transfer learning.
    if training:
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
    if hook is not None:
        from smdebug.pytorch import modes
        hook.set_mode(modes.TRAIN if training else modes.EVAL)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(inputs)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
    if not count:
        raise ValueError("Dataset split is empty")
    return total_loss / count, correct / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN"))
    parser.add_argument("--validation", default=os.environ.get("SM_CHANNEL_VALIDATION"))
    parser.add_argument("--test", default=os.environ.get("SM_CHANNEL_TEST"))
    parser.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    if not args.train or not args.validation:
        parser.error("train and validation channels are required")
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("invalid training hyperparameters")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes, data = make_loaders(args.train, args.validation, args.test, args.batch_size)
    model = make_model(len(classes), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    hook = None
    if args.debug:
        import smdebug.pytorch as smd
        hook = smd.get_hook(create_if_not_exists=True)
        if hook is None:
            raise RuntimeError("Debugger requested but no SageMaker hook configuration was found.")
        hook.register_module(model)
        hook.register_loss(criterion)

    best_loss = float("inf")
    os.makedirs(args.model_dir, exist_ok=True)
    model_path = Path(args.model_dir) / "model.pth"
    for epoch in range(args.epochs):
        train_loss, train_accuracy = run_epoch(model, data[0], criterion, device, optimizer, hook)
        val_loss, val_accuracy = run_epoch(model, data[1], criterion, device, hook=hook)
        print(f"epoch={epoch + 1} train_loss={train_loss:.6f} train_accuracy={train_accuracy:.6f} "
              f"validation_loss={val_loss:.6f} validation_accuracy={val_accuracy:.6f}", flush=True)
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({"state_dict": model.state_dict(), "classes": classes}, model_path)
    if len(data) == 3:
        checkpoint = torch.load(model_path, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
        test_loss, test_accuracy = run_epoch(model, data[2], criterion, device)
        print(f"test_loss={test_loss:.6f} test_accuracy={test_accuracy:.6f}", flush=True)


def model_fn(model_dir):
    checkpoint = torch.load(os.path.join(model_dir, "model.pth"), map_location="cpu")
    model = make_model(len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["classes"]


def input_fn(request_body, content_type):
    if content_type not in ("image/jpeg", "image/png"):
        raise ValueError(f"Unsupported content type: {content_type}")
    return image_transform()(Image.open(io.BytesIO(request_body)).convert("RGB")).unsqueeze(0)


def predict_fn(input_data, model):
    network, classes = model
    with torch.no_grad():
        probabilities = torch.softmax(network(input_data), dim=1)[0]
    index = int(probabilities.argmax().item())
    return {"class": classes[index], "probability": float(probabilities[index].item())}


def output_fn(prediction, accept):
    if accept != "application/json":
        raise ValueError(f"Unsupported accept type: {accept}")
    return json.dumps(prediction), accept


if __name__ == "__main__":
    main()
