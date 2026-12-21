"""Train the dual-branch classifier on a locally installed WILDS CAMELYON17 dataset."""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Resize, ToTensor
from qib_mnist_model import QIBNetDualBranch, train_qib_model, test_qib_model


def batches(items):
    # WILDS returns image, target and metadata for each patch.
    images, targets, _ = zip(*items)
    return torch.stack(images), torch.as_tensor(targets, dtype=torch.long).reshape(-1)


def make_loader(dataset, split, batch_size):
    transform = Compose([Resize((128, 128)), ToTensor()])
    subset = dataset.get_subset(split, transform=transform)
    return DataLoader(subset, batch_size=batch_size, shuffle=split == "train", collate_fn=batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Local WILDS dataset root")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=Path, default=Path("qib_best.pt"))
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    from wilds import get_dataset
    data = get_dataset(dataset="camelyon17", root_dir=str(args.root), download=False)
    train = make_loader(data, "train", args.batch_size)
    val = make_loader(data, "val", args.batch_size)
    torch.manual_seed(17)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = QIBNetDualBranch(device).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    best = float("inf")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        train_qib_model(model, train, optimizer, epoch + 1, device)
        loss = test_qib_model(model, val, device)
        if loss < best:
            torch.save(model.state_dict(), args.out)
            best = loss


if __name__ == "__main__":
    main()
