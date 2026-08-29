# Breast Cancer Diagnosis Prediction

One-class CNN (OC-CNN) approach for detecting breast cancer from mammography images, benchmarked against classic one-class baselines (OC-SVM, Isolation Forest, GMM). Built on the DDSM / CBIS-DDSM datasets.

The main model (`Modele_1_OCCNN.ipynb`) reaches **93% accuracy**, outperforming the OC-SVM, Isolation Forest, and GMM baselines implemented for comparison.

## Notebooks, in order

1. **`Visualisation_DATASET.ipynb`** — Explores the raw DDSM TFRecords: parses images and labels, visualizes samples, and reports class distribution (normal vs. abnormal, and by lesion type: calcification/mass, benign/malignant).
2. **`Separation_de_la_base_de_donnee.ipynb`** — Splits each TFRecords shard into train/test sets and exports the images to a folder structure (`train_images/`, `test_images/`) usable by Keras' `ImageDataGenerator`.
3. **`Modele_1_OCCNN.ipynb`** — Full pipeline: loads and cleans the CBIS-DDSM DICOM/CSV metadata, prepares the training/test image folders, and trains the final one-class CNN (VGG16-based) model. This is the notebook behind the 93% accuracy result.
4. **`Modele_2_OCCNN.ipynb`** — An earlier iteration of the OC-CNN architecture/training setup, kept for reference (lower accuracy, ~82-83%).
5. **`Modele_GMM.ipynb`** — Gaussian Mixture Model baseline. A first attempt reaches high accuracy but 0 precision/recall (it just predicts the majority class due to class imbalance); a small grid search over GMM hyperparameters improves precision but recall stays very low — illustrating why the OC-CNN approach is needed.
6. **`One_svm_Isolation_forest_gmm.ipynb`** — One-Class SVM, Isolation Forest, and GMM baselines on ResNet50 features (with PCA dimensionality reduction), used as additional points of comparison against the main model.

## Data

The DDSM / CBIS-DDSM datasets are not included in this repository (they are large medical imaging datasets with their own usage terms). To rerun these notebooks, download the dataset from [The Cancer Imaging Archive (TCIA)](https://www.cancerimagingarchive.net/) and place it under a local `data/` folder, matching the subfolder structure referenced in each notebook (`data/cbis_ddsm/`, `data/processed/`, etc.).

## Stack

Python, TensorFlow/Keras (VGG16, ResNet50 transfer learning), scikit-learn (One-Class SVM, Isolation Forest, Gaussian Mixture Models, PCA), pandas, matplotlib/seaborn.
