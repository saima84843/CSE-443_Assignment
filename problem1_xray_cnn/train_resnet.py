"""Problem 01 (improved): transfer learning with a pretrained ResNet18.

Differences from train_cnn.py (the from-scratch baseline):
  * ImageNet-pretrained ResNet18, fine-tuned end to end (224x224, 3-channel input)
  * validation set = 15% of the TRAIN folder (stratified), because the official
    val folder has only 16 images and gives a very noisy signal
  * the decision threshold is chosen on that validation set (pneumonia recall >= 0.95)
    and only then applied to the untouched test set

Usage: python train_resnet.py path/to/chest_xray [epochs]
"""
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

root = sys.argv[1]
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
SIZE, BS, SEED = 224, 32, 42
torch.manual_seed(SEED)
np.random.seed(SEED)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev)

mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics
train_tf = transforms.Compose([
    transforms.Grayscale(3), transforms.Resize((SIZE, SIZE)),
    transforms.RandomRotation(10),
    transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ToTensor(), transforms.Normalize(mean, std)])
eval_tf = transforms.Compose([
    transforms.Grayscale(3), transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(), transforms.Normalize(mean, std)])

# two views of the same train folder: augmented for training, plain for validation
full_aug = datasets.ImageFolder(f"{root}/train", train_tf)
full_plain = datasets.ImageFolder(f"{root}/train", eval_tf)
test_ds = datasets.ImageFolder(f"{root}/test", eval_tf)
print("classes:", full_aug.class_to_idx)
pos_idx = full_aug.class_to_idx["PNEUMONIA"]

idx_tr, idx_val = train_test_split(
    np.arange(len(full_aug)), test_size=0.15, stratify=full_aug.targets, random_state=SEED)
train_ds, val_ds = Subset(full_aug, idx_tr), Subset(full_plain, idx_val)
print(f"train {len(train_ds)} | val {len(val_ds)} | test {len(test_ds)}")

mk = lambda ds, sh: DataLoader(ds, BS, shuffle=sh, num_workers=2, pin_memory=True)
train_dl, val_dl, test_dl = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False)

# class imbalance: weight positives by (#neg / #pos) computed on the training subset
tr_targets = np.array(full_aug.targets)[idx_tr]
n_pos = int((tr_targets == pos_idx).sum())
pos_weight = torch.tensor([(len(tr_targets) - n_pos) / n_pos])

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, 1))
model = model.to(dev)

crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(dev))
opt = torch.optim.Adam(model.parameters(), lr=1e-4)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=1, factor=0.3)


def target(y):  # 1 = pneumonia
    return (y == pos_idx).float().unsqueeze(1).to(dev)


def evaluate(dl):
    model.eval()
    probs, ys, loss = [], [], 0.0
    with torch.no_grad():
        for x, y in dl:
            out = model(x.to(dev))
            t = target(y)
            loss += crit(out, t).item() * len(y)
            probs += torch.sigmoid(out).squeeze(1).cpu().tolist()
            ys += t.squeeze(1).cpu().tolist()
    return loss / len(dl.dataset), np.array(probs), np.array(ys)


best, hist = 1e9, []
for ep in range(epochs):
    model.train()
    tl = 0.0
    for x, y in train_dl:
        opt.zero_grad()
        l = crit(model(x.to(dev)), target(y))
        l.backward()
        opt.step()
        tl += l.item() * len(y)
    vl, vp, vy = evaluate(val_dl)
    vacc = float(((vp > 0.5) == (vy == 1)).mean())
    vauc = float(roc_auc_score(vy, vp))
    sched.step(vl)
    hist.append(dict(epoch=ep + 1, train_loss=tl / len(train_ds), val_loss=vl,
                     val_acc=vacc, val_auc=vauc))
    print(hist[-1])
    if vl < best:
        best = vl
        best_epoch = ep + 1
        torch.save(model.state_dict(), "best_resnet.pt")

print("best epoch (lowest val loss):", best_epoch)
model.load_state_dict(torch.load("best_resnet.pt"))

# threshold chosen on validation only: highest threshold that still gives pneumonia recall >= 0.95
_, vp, vy = evaluate(val_dl)
thr = 0.5
for t in np.arange(0.95, 0.04, -0.01):
    pred = vp >= t
    if (pred & (vy == 1)).sum() / (vy == 1).sum() >= 0.95:
        thr = float(t)
        break
print(f"threshold chosen on validation: {thr:.2f}")

_, tp, ty = evaluate(test_dl)
out = dict(history=hist, best_epoch=best_epoch, threshold=thr, test_auc=float(roc_auc_score(ty, tp)))
for name, th in [("threshold_0.5", 0.5), ("threshold_val_tuned", thr)]:
    pred = (tp >= th).astype(int)
    print(f"\n=== test, {name} ({th:.2f}) ===")
    print(classification_report(ty, pred, target_names=["NORMAL", "PNEUMONIA"]))
    cm = confusion_matrix(ty, pred).tolist()
    print("confusion matrix:", cm)
    out[name] = dict(confusion_matrix=cm, accuracy=float((pred == ty).mean()))
print("test AUC:", out["test_auc"])
json.dump(out, open("metrics_resnet.json", "w"), indent=2)
