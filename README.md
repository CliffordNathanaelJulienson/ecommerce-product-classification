# E-Commerce Product Classification

Sorting photos of marketplace products into 11 categories. I built a CNN from scratch, hit a wall at Macro F1 0.556, then switched to a pretrained ResNet18 and beat 70 epochs of the scratch model with a single epoch.

## Results

All measured on a 1,140 image validation set that the models never trained on, so running the notebook reproduces them.

| Model | Image size | Validation Macro F1 |
|---|---|---|
| Scratch CNN, 70 epochs | 128 | 0.556 |
| ResNet18 fine tuned, 20 epochs | 224 | 0.821 |
| **ResNet18 + test time augmentation** | **224** | **0.830** |

For scale, the ResNet18 scored **0.769 after one epoch**. That single epoch beat the scratch CNN's best result across all 70 of its epochs.

The final model scored **0.819** on the hAIplay leaderboard. The test labels are not public, so that number comes from the platform and the notebook cannot recompute it.

## The problem

Marketplaces like Shopee take millions of product uploads from millions of sellers. Every product has to land in the right category or buyers never find it, and tagging by hand is slow and inconsistent. So: given one product photo and nothing else, predict which of 11 categories it belongs to.

The categories are `dress`, `jeans`, `wallet`, `clock`, `woman_shoes`, `chair`, `watch`, `jacket`, `mask`, `cleaning_tool` and `bathroom_accessories`.

The metric is Macro F1. F1 is computed separately for each of the 11 classes and then averaged, with every class weighted the same regardless of size. A model that does well on the big classes and gives up on the small ones scores badly. That is why I weighted the training loss by class frequency rather than leaving it uniform.

## Dataset

A curated subset of the **Shopee Code League 2020 Product Detection** dataset, distributed through the course platform: 4,567 labelled training images and 1,150 unlabelled test images, all 299 by 299 pixels.

**The images are not in this repo.** `train.zip` is 145 MB and `test.zip` is 36 MB, both well past what belongs in git. To run the notebook, put both zip files in `data/` and the first cell unpacks them. `data/README.md` documents the exact layout, and the original Shopee Code League 2020 Product Detection dataset is on Kaggle if you want the full upstream source. The subset here was assembled by the course, so it will not match the Kaggle version file for file.

### The 1,140 images I nearly threw away

The problem statement said 4,567 training images. `train.csv` had 3,427 rows.

Before writing any modelling code I printed the shape of the CSV and listed the folders that came out of the zip. There was a `val/` folder that the problem statement never mentions and the starter notebook never touches, holding exactly 1,140 images. 3,427 + 1,140 = 4,567.

Those images are labelled, just not by the CSV. The folder they sit in *is* the label. So I rebuilt the label table by walking the directories instead of trusting `train.csv`, then checked my table against the CSV everywhere the two overlapped: 3,427 rows cross checked, zero disagreements.

That recovered about 25 percent more training data before any modelling happened, and it cost two minutes of looking at the data rather than assuming the setup was right.

## Approach

**Preprocessing.** Resize, then random horizontal flip, small rotation and mild colour jitter for training. Flips because a product facing the other way is the same product, rotations because uploads are not straight, jitter because sellers photograph things under wildly different lighting. No vertical flips, since upside down furniture does not appear in real listings. The validation transform has no randomness at all, so scores stay comparable between epochs.

Normalisation uses the ImageNet mean and standard deviation from the start. ResNet18 was pretrained expecting exactly those numbers, and using them for both models means the two see identical inputs.

**The split** ships with the data as `train/` and `val/`, so I used it rather than inventing my own. The class proportions match to within 0.05 percent across all 11 classes, which is what a stratified split would have given me anyway.

**Model 1, the scratch CNN.** Four blocks of convolution, batch norm, ReLU and max pool. Channels double each block while the image halves. Instead of flattening the final 8x8x256 volume straight into a Linear layer, which would need over 200,000 weights in one layer, I average each channel to a single number and feed 256 values into one Linear layer. About 392,000 parameters total.

**Model 2, ResNet18.** The early layers of any vision network learn things that are not task specific: edges, corners, textures. ResNet18 already learned those from 1.2 million ImageNet images, roughly 350 times more data than I have. So I keep the whole network, replace only the final layer that maps features to classes (1,000 ImageNet classes becomes my 11), and fine tune the lot at a low learning rate.

Two things change with it. Image size goes from 128 to 224, because ResNet18 was trained at 224 and its filters expect detail at that scale. Learning rate drops from 1e-3 to 1e-4, because the pretrained weights are already good and a large learning rate would destroy them in the first few batches.

**Test time augmentation.** At prediction time each image goes through twice, once normally and once mirrored, and the two probability vectors get added before the argmax. No retraining, double the prediction time, worth +0.008 Macro F1.

## Results in detail

### The scratch CNN ran out of capacity

![Scratch CNN training curves](images/scratch_cnn_curves.png)

I assumed this was overfitting, because that is the usual story when validation stops improving. The curves say otherwise.

Training and validation flatten out together from around epoch 45. Validation loss settles at roughly 1.34 rather than climbing back up. The gap between the two F1 curves stays small and roughly constant at about 0.06. And the giveaway: training Macro F1 tops out around 0.61, meaning the model cannot fit even the data it is being shown.

That is a capacity problem, not a memorisation problem, and it points the opposite way from overfitting. More dropout or heavier augmentation would have made it worse. More epochs would have done nothing. 392,000 parameters learning what an edge is from 3,427 photos is just not enough to work with, which is exactly the situation transfer learning exists for.

### Where transfer learning actually helped

![Per class F1](images/per_class_f1.png)

Every class improved, but unevenly. The classes that were already easy gained least, and the hardest gained most: `cleaning_tool` goes from 0.308 to 0.595, `chair` from 0.396 to 0.778.

What does not change is the ranking of which classes are hard. A better model made everything better without changing what is genuinely ambiguous in the data.

### What the model still gets wrong

![Confusion matrix](images/confusion_matrix_resnet.png)

I had guessed watch against clock would be the sticking point, since both are round faces with hands. I was wrong. ResNet18 gets watch to 0.915 and clock to 0.821 and mixes them up twice each way out of 197.

The real problem is `cleaning_tool` at 0.595 and `bathroom_accessories` at 0.729. They get confused with each other 12 times in each direction, with `chair` leaking into both.

In hindsight that is the obvious answer. A watch and a clock look different once you have learned what a strap is. But a toilet brush is genuinely both a cleaning tool and a bathroom accessory. Those two categories are defined by what an object is *for*, not by what it looks like, so the boundary lives in how a shop wants to file the product rather than in the pixels. No amount of model tuning resolves that. Fixing it would need something the photo does not contain, like the product title.

## What I learned

- **Check the data against what you were told about it.** Two minutes of printing shapes recovered 1,140 training images. That was worth more than any hyperparameter I touched afterwards.
- **Read the curves before naming the problem.** "Validation stopped improving" means overfitting *or* underfitting, and the fixes are opposites. Training F1 stuck at 0.61 was the tell.
- **Transfer learning was the single biggest jump in the project**, worth more than every other change combined. Not because the architecture is cleverer, but because it started from weights that already understood images.
- **Some class boundaries are not visual.** No model reads a photo and knows how a shop files the product.
- **Test time augmentation is nearly free.** Two forward passes, no retraining, a small but real gain.

## Reproduce

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Put `train.zip` and `test.zip` in `data/`, then:

```bash
jupyter lab
```

Open `ecommerce_product_classification.ipynb` and run all cells.

The full run takes about 25 minutes on an Apple M4 using the MPS backend, most of it the two training loops. The notebook picks CUDA, then MPS, then CPU, whichever it finds first. On CPU expect it to take considerably longer.

Written against Python 3.13 with versions pinned in `requirements.txt`. GPU training is not bit for bit deterministic even with seeds fixed, so your numbers will land near these rather than exactly on them.

**If the ResNet18 weights fail to download** with an SSL certificate error, that is a macOS Python install with no root certificates rather than a network problem. `certifi` is in the requirements for this reason:

```bash
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")
```

## Repo layout

```
ecommerce_product_classification.ipynb   the whole project, structured as a report
data/                                    where the zip files go (gitignored)
images/                                  charts exported by the notebook
outputs/                                 generated submission files (gitignored)
```

## Notes

Built during an introductory AI/ML course in summer 2026, on the hAIplay platform (hAIppy). This and a [tabular classification project](https://github.com/CliffordNathanaelJulienson/career-aspiration-prediction) were my first two machine learning projects. The dataset came from the course, drawn from Shopee Code League 2020.

Licensed under the [MIT License](LICENSE).
