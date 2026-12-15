# Problem 01 – Chest X-ray: Pneumonia vs Normal

Goal: classify paediatric chest X-ray images as NORMAL or PNEUMONIA with a CNN.

## Dataset

- Folders `train`, `val`, `test`, each with `NORMAL` and `PNEUMONIA` subfolders (5,856 JPEG images found).

| Split | NORMAL | PNEUMONIA | Total |
|---|---|---|---|
| train | 1341 | 3875 | 5216 |
| val | 8 | 8 | 16 |
| test | 234 | 390 | 624 |

- Looking at the data first, I saw that the classes are imbalanced. Pneumonia images are about 2.9 times more than normal images in the training folder, and make up 62.5% of the test set. Because of this, if a model just blindly guesses "pneumonia" every time, it would still get 62.5% accuracy. That's why we cannot trust accuracy alone here—we also need to look at recall and AUC.

## Approach / Methodology

I built two different models and tested both of them on the exact same test set to see which one works better.

### Model 1 – CNN from scratch (baseline), `train_cnn.py`

- First, I wanted to build a simple, basic CNN from scratch just to see how well a small model can learn on its own without any outside help.
- I resized the X-rays to 150x150 in grayscale and scaled the pixel values between -1 and 1. To stop the model from just memorizing the training images, I added some basic data augmentation like slight rotation, flipping, shifting, and zooming.
- For the architecture, I used 4 blocks of Conv3x3 -> BatchNorm -> ReLU -> MaxPool (with 32, 64, 128, and 128 filters), followed by global average pooling, dropout (0.4), and a dense layer of 64 units before the final output.
- Since pneumonia cases are much higher in number, I used `BCEWithLogitsLoss` with `pos_weight` so the model pays fair attention to both classes. I trained it with Adam (lr 1e-3) for 15 epochs using the official `val` folder (which only has 16 images) and saved the best checkpoint with the lowest validation loss (epoch 7).

### Model 2 – ResNet18 transfer learning (improved), `train_resnet.py`

- Training a small CNN from scratch has its limits, especially on medical images. So for my second model, I decided to use transfer learning with a pretrained ResNet18 model so it could use the visual features it already learned from ImageNet.
- I resized the images to 224x224, copied the grayscale channel 3 times to match RGB format, and normalized them the standard ImageNet way. I replaced the last layer of ResNet18 with a dropout layer and a single output, then fine-tuned the whole network for 8 epochs using Adam (lr 1e-4). I used the same weighted loss as in Model 1, and the best checkpoint (lowest validation loss) was from epoch 8.
- While working on Model 1, I noticed the official `val` folder only has 16 images, which is way too small to judge a model properly. So this time, I took 15% of the `train` folder (783 images) to make a proper validation set, leaving 4433 images for training.
- Instead of just sticking to the default 0.5 cutoff, I used the validation set to pick a better decision threshold that kept pneumonia recall at least 0.95, and then tested that threshold on the test set.

I ran all the training on Google Colab using a T4 GPU (`problem1_colab.ipynb`).

## Results (test set, 624 images)

| Model | Accuracy | ROC-AUC | Pneumonia recall | Missed pneumonia | Normal wrongly flagged |
|---|---|---|---|---|---|
| CNN from scratch (t=0.5) | 0.87 | 0.937 | 0.88 | 48 of 390 | 32 of 234 |
| ResNet18 (t=0.5) | 0.88 | 0.977 | 1.00 | 1 of 390 | 76 of 234 |
| ResNet18 (t=0.95, tuned on val) | 0.93 | 0.977 | 0.98 | 6 of 390 | 36 of 234 |

Confusion matrices ([[TN, FP],[FN, TP]]): CNN `[[202,32],[48,342]]`, ResNet18 t=0.5 `[[158,76],[1,389]]`, ResNet18 t=0.95 `[[198,36],[6,384]]`.

Learning curves: `curves.png` (CNN), `curves_resnet.png` (ResNet18). Raw numbers: `metrics.json`, `metrics_resnet.json`.

## Findings & My Observations from the Graphs

- **Transfer learning wins clearly:** Both models actually learned useful patterns from the X-rays (both scored way higher than the 62.5% baseline). However, ResNet18 performed much better than the scratch CNN—the ROC-AUC jumped from 0.937 to 0.977, and missed pneumonia cases dropped from 48 down to just 6 (at t=0.95).
- **Why AUC matters more here:** Accuracy and recall change a lot depending on where we set the threshold, whereas ROC-AUC stays the same (0.977 for ResNet18). That makes AUC a much fairer way to compare the two models.
- **Finding the right balance with the threshold:** At the default threshold of 0.5, ResNet18 caught almost every single pneumonia case (only missing 1 out of 390), but it also falsely flagged 76 healthy kids as sick. When I raised the threshold to 0.95, those false alarms dropped by more than half (down to 36), accuracy went up to 0.93, and it still caught 98% of the pneumonia cases (only missing 6). In medical screening, missing a sick child is way more dangerous than doing an extra checkup on a healthy one, so keeping recall high while cutting down false alarms is the right direction here (see the threshold note in Limitations).
- **What I noticed in the scratch CNN curves (`curves.png`):** In the left plot (loss), the blue training loss goes down smoothly from around 0.17 to 0.05, showing that the model was learning on the training set. However, the orange validation loss jumps up and down wildly like a zig-zag (spiking above 1.6 at epoch 4, suddenly dropping to ~0.2 at epoch 7, and bouncing back up to 1.1 at epoch 8). Similarly, in the right plot, the validation accuracy bounces all over the place between 50% (at epoch 2) and ~94% (at epoch 7). This crazy jumping happens simply because the official `val` folder only has 16 images—getting even 1 or 2 images wrong swings the accuracy by 6% to 12%.
- **What I noticed in the ResNet18 curves (`curves_resnet.png`):** In contrast, these plots look completely different and much healthier. In the left plot, both the training loss and validation loss drop together cleanly from around 0.07 down to nearly 0.01 by epoch 8, with almost no gap between them (meaning very little overfitting on the validation split). In the right plot, the validation accuracy climbs steadily from ~93.5% at epoch 1 up to over 99% by epoch 8, with only a tiny dip around epoch 5. Using 783 validation images made the training progress much more stable and trustworthy.

## Limitations

- **Tiny validation set for the first model:** As seen in the huge spike at epoch 7 in `curves.png`, picking the best model for the scratch CNN based on only 16 validation images has a lot of luck involved.
- **Possible patient overlap in validation:** ResNet18 reached over 99% accuracy on validation (as shown in `curves_resnet.png`), but got 88–93% on the test set. Since I created the validation set by splitting the train folder, if the same patient had multiple X-rays in the dataset, some of their images might have ended up in both train and validation. That could explain why the validation curve looks slightly too optimistic compared to the test results. I did not check patient IDs, so this is only a likely explanation.
- **The threshold 0.95 is not carefully optimised:** My search for the threshold started at 0.95 and went downwards, and 0.95 already satisfied the recall condition on validation. So 0.95 is just the top of the range I searched, not a proper optimum. It worked well on the test set, but part of that may be luck.
- **More false alarms on normal X-rays:** Even after tuning the threshold, the model still flags healthy X-rays as pneumonia more often than it misses pneumonia. Also, all these images come from a single hospital, so the model wouldn't be ready for real-world hospital use without testing it on data from other places.
- **What could be done next:** Splitting the data by patient ID (so the same patient isn't in both train and validation), searching thresholds over the full range, training for more epochs, or trying out a few other pretrained models could make the results more solid.

## How to run

```
pip install torch torchvision scikit-learn matplotlib
python train_cnn.py path/to/chest_xray 15
python train_resnet.py path/to/chest_xray 8
```

Outputs: `metrics.json`, `metrics_resnet.json` and the best checkpoints (`best_model.pt`, `best_resnet.pt`, not included in the repo). Or open `problem1_colab.ipynb` in Google Colab with a GPU runtime.
