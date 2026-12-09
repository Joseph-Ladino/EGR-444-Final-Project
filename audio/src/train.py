import argparse
import random
from pathlib import Path
import torch
import torch.nn as nn
import yaml
from dataset import build_loaders
from model import build_model
import matplotlib.pyplot as plt

def accuracy(model, loader, device):
    """Compute classification accuracy across a DataLoader."""
    model.eval() # Switch to eval mode so dropout/batchnorm don't act randomly
    correct = 0
    total = 0

    with torch.no_grad(): # Disable gradient tracking during evaluation to save memory and speed up inference
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            preds = model(x).argmax(dim=-1) # Pick the highest-scoring class index per sample and count matches
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / max(total, 1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if torch.cuda.is_available(): device = "cuda"
    elif torch.backends.mps.is_available(): device = "mps"
    else: device = "cpu"
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    # Build train/val/test DataLoaders and initialize TCN classifier
    train_loader, val_loader, test_loader, meta = build_loaders(cfg)
    vocab_size = len(meta["char_to_idx"])
    num_classes = len(meta["labels"])
    model = build_model(vocab_size, num_classes, cfg).to(device)

    # Set up optimizer, cross-entropy loss, and checkpoint output folder
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    loss_fn = nn.CrossEntropyLoss()
    ckpt_path = Path(cfg["data"]["ckpt_path"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_val = 0.0
    train_losses = []
    val_accs = []
    for epoch in range(1, cfg["epochs"] + 1):
        # Train for one pass over training set
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            # Reset gradients, run forward + backward pass, and update weights
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()

            # Accumulate total loss weighted by batch size for an exact epoch average
            running_loss += loss.item() * y.size(0)

        # Evaluate on validation data and log progress
        val_acc = accuracy(model, val_loader, device)
        avg_loss = running_loss / len(train_loader.dataset)
        train_losses.append(avg_loss)
        val_accs.append(val_acc)
        print(f"Epoch {epoch:02d} | Loss: {avg_loss:.4f} | Val Acc: {val_acc:.4f}")

        # Save a checkpoint whenever validation accuracy matches or beats the best score so far
        if val_acc >= best_val:
            best_val = val_acc
            checkpoint = {"cfg": cfg, "model_state": model.state_dict(), "char_to_idx": meta["char_to_idx"], "idx_to_label": meta["idx_to_label"]}
            torch.save(checkpoint, ckpt_path)
        scheduler.step()

   # Load best saved checkpoint before running final test evaluation
    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state"])
    test_acc = accuracy(model, test_loader, device)
    print(f"Test Acc: {test_acc:.4f}")
    epochs_axis = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs_axis, train_losses, marker="o", linewidth=1.8)
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs_axis, val_accs, marker="o", linewidth=1.8)
    ax2.set_title("Validation Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(f"Training Summary (Test Acc: {test_acc:.4f})")
    fig.tight_layout()

    plot_path = ckpt_path.parent / "training_curves.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    print(f"Saved plot to {plot_path}")

if __name__ == "__main__":
    main()