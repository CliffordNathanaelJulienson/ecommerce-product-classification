# Dataset goes here

This folder is empty in the repo because the images are too large to commit
(`train.zip` is 145 MB, `test.zip` is 36 MB).

Drop both zip files in this folder:

```
data/
├── train.zip
└── test.zip
```

The first cell of the notebook unpacks them and skips the work on later runs.
After extraction the folder looks like this:

```
data/
├── train.zip
├── test.zip
├── train.csv          3,427 rows, filename and category
├── train/00 .. 40/    3,427 images, one folder per category code
├── val/00 .. 40/      1,140 images, same category codes
├── test/              1,150 unlabelled images
└── Users/.../test_public.csv    ids and paths for the test images
```

Note that `train.csv` only lists the images under `train/`. The 1,140 images
under `val/` are labelled by the folder they sit in and are not in the CSV at
all. The notebook explains this in section 2.

See the main README for where the data comes from.
