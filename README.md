# Plant Species & Disease Detector (CNN)

🌿 **[Try the live app](https://plant-species-disease-detector-vyajcse6bjtftuh52e8q9k.streamlit.app/)**

Classifies leaf photos into **plant species + disease/health status** in one
model, trained on the PlantVillage dataset (class folders like
`Tomato___Early_blight`, `Apple___healthy`).

## 1. Setup

```bash
pip install -r requirements.txt
```

## 2. Get the data

Download PlantVillage from Kaggle:
https://www.kaggle.com/datasets/emmarex/plantdisease
(or search "New Plant Diseases Dataset (Augmented)" for a version that's
already split into train/valid).

If your download is one folder per class with no split, run:

```bash
python dataset_setup.py
```
and use `split_dataset()` (see the docstring in that file) to create:

```
data/
    train/<Species___Condition>/*.jpg
    val/<Species___Condition>/*.jpg
```

## 3. Train

```bash
python train.py --data_dir data --epochs 20 --model_type transfer
```

- `--model_type transfer` uses a MobileNetV2 backbone (pretrained on
  ImageNet) — recommended, trains faster and gets higher accuracy with
  less data.
- `--model_type custom` uses a CNN built from scratch, useful if your
  assignment/report requires showing a custom architecture.

This saves:
- `saved_model/plant_model.keras` — the trained model
- `saved_model/class_names.json` — label list (needed at inference time)
- `saved_model/best_model.keras` — best checkpoint during training

## 4. Test it with the app

```bash
streamlit run app.py
```

Upload a leaf photo, and it will show:
- Predicted species
- Disease / healthy status
- Confidence
- Top-3 predictions

## Notes / tips

- Input images are resized to 224x224 (see `IMG_SIZE` in `model.py`).
- Data augmentation (flip, rotation, zoom, contrast) is applied during
  training only, via `train.py`.
- Training uses early stopping + learning-rate reduction on plateau, so
  it's safe to set `--epochs` higher than you need.
- If you only care about **disease detection** (not species), you can
  still use this same pipeline — the model will just implicitly learn
  species too since it's baked into the class label. To report disease
  accuracy separately from species accuracy, use `parse_label()` in
  `dataset_setup.py` to split predictions and compute per-task accuracy
  in a small evaluation script.
- For a research report/thesis, worth reporting: accuracy, confusion
  matrix, precision/recall per class, and training/validation curves.
  `train.py`'s `history` object has everything needed for the curves —
  ask me to add a script to plot/export `saved_model/best_model.keras`
  metrics if you need that.
