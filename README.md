# Cat vs Dog Classification (Transfer Learning)

This project trains a **binary image classifier** to distinguish **cats vs dogs** using **TensorFlow/Keras** with **transfer learning**.

The main work is in:

- `Cat-And-Dog-Classification.ipynb`
## What You Did (Workflow)

- Set up reproducible training (random seeds).
- Loaded images from folders using `tf.keras.utils.image_dataset_from_directory`.
- Built a transfer-learning model using an **ImageNet-pretrained EfficientNetV2B0** backbone.
- Trained in 2 stages:
  - **Stage A (Head training)**: backbone frozen.
  - **Stage B (Fine-tuning, optional)**: unfreeze top layers + keep BatchNorm frozen.
- Saved the best checkpoint during training and evaluated on the held-out test set.
- Added a small helper function for single-image inference.

## Dataset Structure (Expected)

Place data inside the project folder like this:

```
Data/
  training_set/
    training_set/
      cats/
      dogs/
  test_set/
    cats/
    dogs/
```

## Tech Stack

- Python
- TensorFlow / Keras (you ran with TensorFlow `2.21.0`)

## Data Loading

The notebook creates datasets like this:

- Training/validation split is created from `Data/training_set/training_set` using `validation_split=0.15`.
- Test dataset is loaded from `Data/test_set` and is **not used for training**.

Key settings:

- `IMG_SIZE = (224, 224)`
- `BATCH_SIZE = 32`
- Labels: binary (`label_mode="binary"`)

Datasets are optimized with caching and prefetch:

- `ds.cache().prefetch(tf.data.AUTOTUNE)`

## Model Used

### Backbone

- **EfficientNetV2B0** (`keras.applications.EfficientNetV2B0`)
- Weights: **ImageNet** (`weights="imagenet"`)
- Top removed: `include_top=False`

### Preprocessing

- Uses `keras.applications.efficientnet_v2.preprocess_input`.

### Augmentation

Applied only during training:

- `RandomFlip("horizontal")`
- `RandomRotation(0.08)`
- `RandomZoom(0.15)`

### Classification Head

- Global Average Pooling
- Dropout (`0.25`)
- Dense(1) with sigmoid

The final Dense outputs are forced to `float32` for numerical stability:

- `Dense(..., dtype="float32")`

### Metrics

Compiled with:

- `BinaryAccuracy(name="acc")`
- `AUC(name="auc")`

## Training

### Stage A: Head Training

- Backbone frozen (`base_model.trainable = False`)
- Optimizer: Adam, `lr=3e-4`
- Epochs: `EPOCHS_HEAD = 15`

### Callbacks

Checkpoints and training control:

- `ModelCheckpoint` saving best model to:
  - `checkpoints/best.keras`
  - monitored on `val_auc` (maximize)
- `EarlyStopping` (patience 6, restores best weights)
- `ReduceLROnPlateau` (factor 0.5, patience 2)

### Stage B: Fine-Tuning (Optional)

Controlled by:

- `DO_FINE_TUNE = True` (set to `False` to skip)

Fine-tuning strategy:

- Unfreeze backbone (`base_model.trainable = True`)
- Keep BatchNorm layers frozen for stability
- Unfreeze only the top layers:
  - `UNFREEZE_TOP_LAYERS = 60`

Fine-tuning compile:

- Optimizer: Adam, `lr=1e-5`
- Epochs: `EPOCHS_FT = 10`

## Evaluation

Evaluation is done on the test dataset using the best saved checkpoint:

- Loads `checkpoints/best.keras` if it exists
- Runs `model.evaluate(test_ds)`
- Prints:
  - `test_loss`
  - `test_acc`
  - `test_auc`

## Inference (Single Image)

The notebook includes:

- `predict_image(path: str) -> (probability, label)`

It:

- Loads an image
- Resizes to `IMG_SIZE`
- Runs the model
- Returns predicted probability and predicted label

## Outputs

- Best checkpoint:
  - `checkpoints/best.keras`

## How To Run

1. Ensure the dataset folder structure matches the expected layout.
2. Open `Cat-And-Dog-Classification.ipynb`.
3. Run cells top-to-bottom.
4. (Optional) set `DO_FINE_TUNE = False` if you want faster training.

## Notes

- Mixed precision is included as an optional speed-up (only applies on compatible GPUs). If no compatible GPU is detected, it stays in float32.
