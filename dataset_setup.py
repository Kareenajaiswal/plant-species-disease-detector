"""
Dataset setup helper for the PlantVillage dataset.

Expected folder structure (this is exactly how PlantVillage ships / how
Kaggle versions of it are organized):

    data/
        train/
            Apple___Apple_scab/
                img1.jpg
                img2.jpg
                ...
            Apple___Black_rot/
                ...
            Tomato___Late_blight/
                ...
            Tomato___healthy/
                ...
        val/
            Apple___Apple_scab/
                ...
            ...

Each folder name encodes BOTH the plant species and the condition,
separated by "___", e.g.:
    "Tomato___Early_blight"   -> species=Tomato, condition=Early_blight
    "Apple___healthy"         -> species=Apple,  condition=healthy

HOW TO GET THE DATA
--------------------
1. Download PlantVillage from Kaggle:
   https://www.kaggle.com/datasets/emmarex/plantdisease
   (or the "New Plant Diseases Dataset (Augmented)" variant, which
   already comes pre-split into train/valid folders).

2. If your download is a single folder per class with no train/val
   split, run split_dataset() below to create one automatically.

3. Point DATA_DIR in train.py at the resulting data/ folder.
"""

import os
import shutil
import random


def split_dataset(source_dir, dest_dir, val_ratio=0.2, seed=42):
    """
    Splits a flat folder-per-class dataset into train/ and val/ subfolders.

    source_dir: path containing one folder per class (e.g. the raw
                Kaggle download, with folders like 'Tomato___Late_blight')
    dest_dir:   output path; will contain dest_dir/train and dest_dir/val
    """
    random.seed(seed)
    classes = [d for d in os.listdir(source_dir)
               if os.path.isdir(os.path.join(source_dir, d))]

    for cls in classes:
        cls_path = os.path.join(source_dir, cls)
        images = [f for f in os.listdir(cls_path)
                  if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(images)

        split_idx = int(len(images) * (1 - val_ratio))
        train_imgs, val_imgs = images[:split_idx], images[split_idx:]

        for subset, imgs in [('train', train_imgs), ('val', val_imgs)]:
            out_dir = os.path.join(dest_dir, subset, cls)
            os.makedirs(out_dir, exist_ok=True)
            for img in imgs:
                shutil.copy(
                    os.path.join(cls_path, img),
                    os.path.join(out_dir, img)
                )

        print(f"{cls}: {len(train_imgs)} train, {len(val_imgs)} val")

    print(f"\nDone. Dataset ready at: {dest_dir}")


SPECIES_PREFIXES = ['Pepper__bell', 'Potato', 'Tomato', 'Apple', 'Corn',
                     'Grape', 'Peach', 'Strawberry', 'Cherry', 'Squash',
                     'Soybean', 'Raspberry', 'Blueberry', 'Orange']


def parse_label(class_folder_name):
    """
    Splits a PlantVillage-style folder name into (species, condition).
    Handles inconsistent underscore counts across the raw dataset, e.g.:
        'Potato___Early_blight'    -> ('Potato', 'Early blight')
        'Tomato_Early_blight'      -> ('Tomato', 'Early blight')
        'Tomato__Target_Spot'      -> ('Tomato', 'Target Spot')
        'Pepper__bell___healthy'   -> ('Pepper, bell', 'healthy')
    """
    for prefix in sorted(SPECIES_PREFIXES, key=len, reverse=True):
        if class_folder_name.startswith(prefix):
            species = prefix.replace('__', ', ').replace('_', ' ')
            condition = class_folder_name[len(prefix):].lstrip('_').replace('_', ' ')
            return species, (condition if condition else 'unknown')

    # Fallback for anything not in the known list
    if '___' in class_folder_name:
        species, condition = class_folder_name.split('___', 1)
    elif '_' in class_folder_name:
        species, condition = class_folder_name.split('_', 1)
    else:
        species, condition = class_folder_name, 'unknown'
    return species.replace('_', ' '), condition.replace('_', ' ')


if __name__ == '__main__':
    # Example usage:
    # split_dataset('raw_plantvillage', 'data', val_ratio=0.2)
    print(__doc__)
