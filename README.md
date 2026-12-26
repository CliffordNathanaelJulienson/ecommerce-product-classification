# E-Commerce Product Classification

Sorting product photos into 11 categories. I built a CNN from scratch and it stopped at 0.556 Macro F1. A pretrained ResNet18 got to 0.830.

## Results

| Model | Image size | Validation Macro F1 |
|---|---|---|
| My CNN, 70 epochs | 128 | 0.556 |
| ResNet18, 1 epoch | 224 | 0.769 |
| ResNet18, best of 20 epochs | 224 | 0.821 |
| ResNet18 with test time augmentation | 224 | **0.830** |

The final model scored **0.819** on the hidden hAIplay test set. That is the cleaner number, because I picked the best epoch on the same 1,140 validation images that give 0.830.

Macro F1 averages the F1 of all 11 classes, so every class counts the same.

## A folder nobody mentioned

The problem page said 4,567 training images. `train.csv` had 3,427 rows.

The missing 1,140 were in a `val/` folder that the page never mentions. They had labels too, because each image sits in a folder named after its category. I rebuilt the label table from the folders and checked it against the CSV: 3,427 rows, no disagreements.

I trained on the 3,427 and used the 1,140 for validation.

## Why my CNN stopped

![Scratch CNN training curves](images/scratch_cnn_curves.png)

I guessed overfitting. But training F1 only reached about 0.61, and validation was about 0.06 below it. The model could not fit the images it was training on, so it was underfitting.

I think 392,203 parameters was too small, but I never tried a bigger CNN. The learning rate had also been halved 8 times by the end, which could explain part of the flat line.

ResNet18 starts from weights trained on 1.2 million ImageNet photos. I replaced its last layer with one for my 11 classes and trained the whole network at a low learning rate.

## What it still gets wrong

![Confusion matrix](images/confusion_matrix_resnet.png)

I expected watches and clocks to be the problem. They were mixed up only 4 times out of 197 images.

The hard pair is `cleaning_tool` (0.595) and `bathroom_accessories` (0.729), mixed up 24 times out of 210. A toilet brush could go in either one. The product title might settle it, but the photo can't.

## Run it

The images are too big for git. Put `train.zip` and `test.zip` from the course in `data/` ([layout here](data/README.md)), then:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Open `ecommerce_product_classification.ipynb` and run all cells. It takes about 25 minutes on an Apple M4. GPU training is not exact, so your numbers will be close to mine but not the same.

If the ResNet18 download fails with an SSL error on a Mac, run this first:

```bash
export SSL_CERT_FILE=$(python -c "import certifi; print(certifi.where())")
```

## Notes

Built in summer 2026 during an introductory AI/ML course on the hAIplay platform (hAIppy). The course supplied the data, a subset of Shopee Code League 2020, and the `ProductDataset` class. My other project from the course is [Career Aspiration Prediction](https://github.com/CliffordNathanaelJulienson/career-aspiration-prediction).

[MIT License](LICENSE)
