import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from dataloader import train_loader, val_loader
from metrics import calculate_dice, calculate_iou
from model import unet_model, loss_fn, optimizer, cosine_scheduler
from lightning.pytorch.callbacks.early_stopping import EarlyStopping


def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def plot_pair(epochs, train_vals, val_vals, title, ylabel, filename):
    plt.figure(figsize=(6, 4))
    plt.plot(epochs, train_vals, label="Train")
    plt.plot(epochs, val_vals, label="Val")
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=200)
    plt.close()

#Freeze encoder layers for first 10 epochs, then unfreeze layer3 and layer4 for fine-tuning
def freeze_encoder(model):
    for param in model.encoder.parameters():
        param.requires_grad = False


def unfreeze_encoder_layers(model, layers=("layer3", "layer4")):
    for name, param in model.encoder.named_parameters():
        if any(layer in name for layer in layers):
            param.requires_grad = True

#Keep BatchNorm layers in eval mode to prevent running stats updates during training (important for pretrained encoders)
def keep_batchnorm_eval(model):
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()


# Main training loop with mixed precision, cosine annealing scheduler, and early stopping
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    model = unet_model.to(device)
    scaler = GradScaler("cuda", enabled=True)
    print(f"Using device: {device}")

    os.makedirs("matplotlib_graphs", exist_ok=True)

    # ---------------- Training params ----------------
    num_epochs = 150
    patience = 15
    early_stopping = EarlyStopping(monitor="val_dice", 
                                   patience=patience, 
                                   verbose=True, 
                                   mode="max")

    history = {
        "train_loss": [], "val_loss": [],
        "train_dice": [], "val_dice": [],
        "train_iou": [], "val_iou": [],
        "lr": []
    }

    # Initial freeze of encoder layers
    freeze_encoder(model)

    #Train loop
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")

        # Unfreeze encoder layers after 10 epochs for fine-tuning
        if epoch == 10:
            unfreeze_encoder_layers(model, layers=("layer3", "layer4"))

        if epoch >= 10:
            cosine_scheduler.step()

        #training
        model.train()
        keep_batchnorm_eval(model) #this is added for deeplabv3plus model, when Unet training remove this or commentout 

        train_loss = train_dice = train_iou = 0.0

        for imgs, masks in tqdm(train_loader, desc="[Train]", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda"):
                logits = model(imgs)
                loss = loss_fn(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            train_dice += calculate_dice(logits, masks)
            train_iou += calculate_iou(logits, masks)

        train_loss /= len(train_loader)
        train_dice /= len(train_loader)
        train_iou /= len(train_loader)

        #validation
        model.eval()
        val_loss = val_dice = val_iou = 0.0

        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc="[Val]", leave=False):
                imgs = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)

                with autocast("cuda"):
                    logits = model(imgs)
                    loss = loss_fn(logits, masks)

                val_loss += loss.item()
                val_dice += calculate_dice(logits, masks)
                val_iou += calculate_iou(logits, masks)

        val_loss /= len(val_loader)
        val_dice /= len(val_loader)
        val_iou /= len(val_loader)

        current_lr = optimizer.param_groups[0]["lr"]

        # ---------------- LOG ----------------
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_dice"].append(train_dice)
        history["val_dice"].append(val_dice)
        history["train_iou"].append(train_iou)
        history["val_iou"].append(val_iou)
        history["lr"].append(current_lr)

        print(f"Loss: Train={train_loss:.4f}, Val={val_loss:.4f}")
        print(f"Dice: Train={train_dice:.4f}, Val={val_dice:.4f}")
        print(f"IoU:  Train={train_iou:.4f}, Val={val_iou:.4f}")
        print(f"LR:   {current_lr:.6f}")

        # Early stopping and best model saving
        early_stopping(val_dice, model)
        
        if early_stopping.best_score is not None:
            torch.save(model.state_dict(), "best_unet_resnet34.pth")
            print(f"Saved new best model with Val Dice: {val_dice:.4f}")
        
        if early_stopping.early_stop:
            print("Early stopping triggered")
            break

    # Save final model after training completes
    torch.save(model.state_dict(), "final_unet_resnet34.pth")

    epochs = np.arange(1, len(history["train_loss"]) + 1)

    plot_pair(epochs, history["train_loss"], history["val_loss"],
              "Loss vs Epoch", "Loss", "matplotlib_graphs/loss.png")

    plot_pair(epochs, history["train_dice"], history["val_dice"],
              "Dice vs Epoch", "Dice", "matplotlib_graphs/dice.png")

    plot_pair(epochs, history["train_iou"], history["val_iou"],
              "IoU vs Epoch", "IoU", "matplotlib_graphs/iou.png")

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, history["lr"])
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.title("Learning Rate Schedule")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("matplotlib_graphs/lr.png", dpi=200)
    plt.close()

    print(f"\n✅ Training finished | Best Val Dice = {-early_stopping.best_score:.4f}")
    print("📁 Plots saved in folder: matplotlib_graphs")


if __name__ == "__main__":
    main()
