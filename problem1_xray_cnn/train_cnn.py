"""Problem 01: CNN for chest X-ray Pneumonia vs Normal (PyTorch).

Usage: python train_cnn.py path/to/chest_xray [epochs]
Expects <root>/{train,val,test}/{NORMAL,PNEUMONIA}/*.jpeg
"""
import sys
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

root = sys.argv[1]
epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 15
SIZE, BS = 150, 32
torch.manual_seed(42)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

norm = transforms.Normalize([0.5], [0.5])
train_tf = transforms.Compose([
    transforms.Grayscale(1), transforms.Resize((SIZE, SIZE)),
    transforms.RandomRotation(10), transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(0, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ToTensor(), norm])
eval_tf = transforms.Compose([transforms.Grayscale(1), transforms.Resize((SIZE, SIZE)),
                              transforms.ToTensor(), norm])

train_ds = datasets.ImageFolder(f"{root}/train", train_tf)
val_ds = datasets.ImageFolder(f"{root}/val", eval_tf)
test_ds = datasets.ImageFolder(f"{root}/test", eval_tf)
print("classes:", train_ds.class_to_idx)
mk = lambda ds, sh: DataLoader(ds, BS, shuffle=sh, num_workers=2)
train_dl, val_dl, test_dl = mk(train_ds, True), mk(val_ds, False), mk(test_ds, False)

# class imbalance (pneumonia ~3x normal) -> weighted loss
counts = torch.bincount(torch.tensor(train_ds.targets))
pos_idx = train_ds.class_to_idx["PNEUMONIA"]
pos_weight = (counts.sum() - counts[pos_idx]) / counts[pos_idx]


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                         nn.MaxPool2d(2))


model = nn.Sequential(
    block(1, 32), block(32, 64), block(64, 128), block(128, 128),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4),
    nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)

crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(dev))
opt = torch.optim.Adam(model.parameters(), 1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=2, factor=0.3)


def target(y):  # 1 = pneumonia regardless of folder ordering
    return (y == pos_idx).float().unsqueeze(1).to(dev)


def evaluate(dl):
    model.eval(); ps, ys, loss = [], [], 0
    with torch.no_grad():
        for x, y in dl:
            out = model(x.to(dev)); t = target(y)
            loss += crit(out, t).item() * len(y)
            ps += torch.sigmoid(out).squeeze(1).cpu().tolist(); ys += t.squeeze(1).cpu().tolist()
    return loss / len(dl.dataset), ps, ys


best, hist = 1e9, []
for ep in range(epochs):
    model.train(); tl = 0
    for x, y in train_dl:
        opt.zero_grad(); l = crit(model(x.to(dev)), target(y)); l.backward(); opt.step()
        tl += l.item() * len(y)
    vl, vp, vy = evaluate(val_dl)
    vacc = sum((p > .5) == bool(t) for p, t in zip(vp, vy)) / len(vy)
    sched.step(vl); hist.append(dict(epoch=ep + 1, train_loss=tl / len(train_ds), val_loss=vl, val_acc=vacc))
    print(hist[-1])
    if vl < best:
        best = vl; torch.save(model.state_dict(), "best_model.pt")

model.load_state_dict(torch.load("best_model.pt"))
_, p, y = evaluate(test_dl)
pred = [int(v > .5) for v in p]
print(classification_report(y, pred, target_names=["NORMAL", "PNEUMONIA"]))
print("confusion matrix:", confusion_matrix(y, pred).tolist(), "AUC:", roc_auc_score(y, p))
json.dump(dict(history=hist, test_auc=roc_auc_score(y, p),
               confusion_matrix=confusion_matrix(y, pred).tolist()), open("metrics.json", "w"), indent=2)
