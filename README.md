# Detection and Segmentation of Liver Tumors

Automatic liver and liver-tumor segmentation on abdominal CT scans, with tumor detection (bounding boxes) derived from the predicted masks. The project uses a U-Net with a pretrained ResNet34 encoder, trained on the LiTS17 dataset, and ships with an interactive Streamlit demo.

> **Disclaimer:** This is a research and educational prototype. It is not a medical device and must not be used for diagnosis or any clinical decision.

---

## Table of Contents

1. [Highlights](#highlights)
2. [Results](#results)
3. [Dataset](#dataset)
4. [Method](#method)
5. [Repository Structure](#repository-structure)
6. [Installation](#installation)
7. [Running the Demo](#running-the-demo)
8. [Using the App](#using-the-app)
9. [Reproducing the Training](#reproducing-the-training)
10. [Limitations](#limitations)
11. [Future Work](#future-work)
12. [References](#references)
13. [License and Data Terms](#license-and-data-terms)

---

## Highlights

- **Segmentation** of three classes: background, liver, tumor.
- **2.5D input**: each sample is a stack of three neighbouring CT slices (previous, current, next), which gives 3D context at the cost of a 2D model.
- **Pretrained encoder**: ResNet34 with ImageNet weights inside a U-Net decoder.
- **Tumor detection** by running connected-component analysis on the predicted tumor mask and drawing a bounding box around every component.
- **Patient-wise data split**, so no patient appears in more than one of train, validation, and test.
- **Streamlit app** for uploading a CT volume (or a single slice) and viewing masks, boxes, and a per-volume summary.

---

## Results

All numbers below are measured on the held-out **test set (9 patients, 1,216 slices that contain liver)**. The test set was used only once, after the model was selected on the validation set.

### Segmentation (pixel level)

| Class | Dice | IoU | Precision | Recall |
|-------|-----:|----:|----------:|-------:|
| Liver | 0.971 | 0.943 | 0.963 | 0.979 |
| Tumor | 0.777 | 0.635 | 0.833 | 0.728 |

### Tumor detection (lesion level, 2D slices, IoU >= 0.3)

| Metric | Value |
|--------|------:|
| True positives | 478 |
| False positives | 139 |
| False negatives | 143 |
| Precision | 0.775 |
| Recall | 0.770 |
| F1 score | 0.772 |
| Tumor slices found | 347 / 367 |
| False-alarm slices | 62 / 849 |

### Baseline vs. final model

| | Baseline (v1) | Final (v2) |
|---|---|---|
| Input | 1 slice, 256 x 256 | 3 slices (2.5D), 384 x 384 |
| Network | U-Net from scratch | U-Net with pretrained ResNet34 |
| Liver Dice | 0.958 | **0.971** |
| Tumor Dice | 0.700 | **0.777** |
| Tumor IoU | 0.538 | **0.635** |
| Lesion recall | 0.616 | **0.770** |
| Lesion F1 | 0.693 | **0.772** |
| Tumor slices found | 308 / 366 | **347 / 367** |
| False-alarm slices | **48 / 850** | 62 / 849 |

The largest gain is in lesion recall: higher resolution and neighbouring-slice context help the model find small tumors. The price is slightly more false alarms.

### Comparison with the LiTS benchmark

The LiTS paper reports best tumor Dice scores of 0.674 to 0.739 across the challenge events. The numbers in this project are in a similar range, but **they are not directly comparable**: this project uses a small 9-patient test split, evaluates in 2D, and only on slices that contain liver, while the challenge used a hidden test set of 70 volumes with 3D evaluation.

---

## Dataset

- **Source:** LiTS17 (Liver Tumor Segmentation Challenge, ISBI/MICCAI 2017).
- **Kaggle copy used here:** <https://www.kaggle.com/datasets/andrewmvd/liver-tumor-segmentation>
- **Official page:** <https://competitions.codalab.org/competitions/17094> (also <https://www.lits-challenge.com>)
- **Format:** NIfTI files, `volume-X.nii` (CT scan) and `segmentation-X.nii` (mask).
- **Mask labels:** 0 = background, 1 = liver, 2 = tumor.

The Kaggle copy contains 131 segmentation files but only **51 matching CT volumes**, so the 51 volumes that have both a scan and a mask were used.

| Split | Patients | Slices (liver present) | Slices with tumor |
|-------|---------:|-----------------------:|------------------:|
| Train | 35 | 4,712 | 1,490 |
| Validation | 7 | 874 | 266 |
| Test | 9 | 1,216 | 404 |

The split is done per patient with a fixed random seed (42).

---

## Method

### Preprocessing

1. Clip CT intensities to the soft-tissue window of -100 to 400 HU and scale to 0-255.
2. Keep only slices whose mask contains liver.
3. Build a 2.5D sample from slices `i-1`, `i`, `i+1` (edge slices are repeated).
4. Resize to 384 x 384 (area interpolation for images, nearest neighbour for masks).
5. At load time, normalize with ImageNet mean and standard deviation.

### Model

- `segmentation_models_pytorch.Unet` with a `resnet34` encoder, 3 input channels, 3 output classes (about 24.4 M parameters).
- ImageNet weights are used to initialize the encoder during training. The saved checkpoint already contains all trained weights, so no download is needed for inference.

### Training

| Setting | Value |
|---------|-------|
| Loss | Cross-entropy (class weights 1, 1, 4) + Dice loss on liver and tumor |
| Optimizer | AdamW, weight decay 1e-2 |
| Learning rate | OneCycle schedule, encoder 2e-4, decoder 1e-3 |
| Batch size | 8 |
| Precision | Mixed precision (fp16) |
| Gradient clipping | 1.0 |
| Max epochs | 30 |
| Early stopping | Patience 8 epochs (minimum 10 epochs) |
| Result | Stopped at epoch 21, best model from epoch 13 (validation mean Dice 0.838) |
| Hardware | Kaggle Tesla T4, about 93 seconds per epoch |

**Augmentation** (training only): rotation of +/-15 degrees, scaling of 0.85 to 1.15, shifts of up to 25 pixels, gamma change, brightness and contrast change, and light Gaussian noise. Flips are not used because they change normal anatomy.

**Overfitting control:** pretrained encoder, strong augmentation, weight decay, gradient clipping, early stopping, and selecting the checkpoint by validation Dice rather than taking the last epoch.

### Tumor detection

Detection is derived from segmentation. On every slice:

1. Run connected-component labeling on the predicted tumor class.
2. Discard components smaller than 22 pixels (noise).
3. Draw one bounding box per remaining component.

A predicted box counts as a true positive when its IoU with an unmatched ground-truth box (built the same way from the ground-truth mask) is at least 0.3.

---

## Repository Structure

```
Detection-and-Segmentation-of-Liver-Tumors/
├── app.py                          # Streamlit demo
├── requirements.txt                # Python dependencies
├── README.md                       # This file
├── unet_resnet34_checkpoint.pth    # Model weights + config (used by the app)
├── best_unet_v2_weights.pth        # Weights only (same model)
├── test_metrics.json               # Test-set segmentation and detection metrics
├── history.csv / history.json      # Per-epoch training history
├── training_curves.png             # Train vs. validation curves
├── confusion_matrix.png / .npy     # Test-set confusion matrix
├── test_predictions.npz            # Predicted and true test masks
├── test_bounding_boxes.json        # Predicted and true boxes per test slice
└── prediction_images/              # Example test predictions (20 images)
```

You only need **one** of the two `.pth` files to run the app. The checkpoint files are about 98 MB each, so for a GitHub repository use [Git LFS](https://git-lfs.com/) or attach the weights to a GitHub Release.

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/Detection-and-Segmentation-of-Liver-Tumors.git
cd Detection-and-Segmentation-of-Liver-Tumors

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

Python 3.9 to 3.12 is recommended. A GPU is optional: the app runs on CPU, but analysing a full volume is much faster on a CUDA GPU.

---

## Running the Demo

```bash
streamlit run app.py --server.maxUploadSize 1024
```

The `--server.maxUploadSize 1024` option raises the upload limit to 1 GB, because LiTS volumes are often larger than Streamlit's default limit of 200 MB.

The app looks for `unet_resnet34_checkpoint.pth` (or `best_unet_v2_weights.pth`) in the same folder as `app.py`, then in `results/` and `models/`. You can also enter a custom path in the sidebar.

---

## Using the App

**Volume mode (recommended)**

1. Choose *CT volume (.nii / .nii.gz)* in the sidebar and upload a file such as `volume-0.nii` from LiTS.
2. Move the slice slider to inspect any slice. The model runs on the selected slice immediately.
3. Press **Analyze full volume** to process every slice. You then get a per-slice tumor chart, the number of slices with tumor candidates, the total number of boxes, and a button that jumps to the slice with the largest tumor area.
4. Download the overlay image or the detections as JSON.

**Single image mode**

Upload a PNG or JPG slice. The slice is repeated in all three channels, so accuracy is lower than in volume mode. Use a soft-tissue window (about -100 to 400 HU).

**Sidebar controls:** minimum tumor area for detection, overlay opacity, and toggles for the liver mask, tumor mask, and bounding boxes.

**Model performance tab:** shows the test metrics, training curves, confusion matrix, and example predictions.

---

## Reproducing the Training

The model was trained in a Kaggle notebook (GPU: Tesla T4) with these steps:

1. Attach the dataset `andrewmvd/liver-tumor-segmentation` and pair each `volume-X.nii` with `segmentation-X.nii`.
2. Create a patient-wise split of 70% train, 15% validation, and 15% test with seed 42.
3. Preprocess each split into 2.5D arrays of shape `(N, 3, 384, 384)` as described above.
4. Train the U-Net (ResNet34) with the settings in the [Training](#training) table.
5. Evaluate the best validation checkpoint once on the test set and save the metrics, predictions, and figures.

Training notebook: *[add your Kaggle notebook link here]*

---

## Limitations

- **Small dataset:** only 51 CT volumes were available in the Kaggle copy, and the test set contains only 9 patients, so the reported numbers can change noticeably with a different split.
- **2D evaluation:** detection is measured slice by slice, not as 3D lesions, so it is not directly comparable with published 3D benchmarks.
- **Liver slices only:** training and testing use only slices that contain liver. On slices without liver the model may produce false positives.
- **Small tumors:** very small lesions are still missed more often than large ones, and about a quarter of tumor pixels are labeled as liver, mostly along tumor boundaries.
- **Detection from segmentation:** boxes come from connected components, so touching tumors can merge into one box.
- **Orientation and intensity:** the model expects LiTS-style volumes in Hounsfield units. Scans with a different orientation or intensity scaling may need preprocessing.
- **Not clinically validated.**

---

## Future Work

- Train on all 131 LiTS volumes (or the Medical Segmentation Decathlon liver task) and use cross-validation.
- Try a fully 3D network or nnU-Net.
- Add a dedicated detector (for example Faster R-CNN or YOLO) trained on boxes derived from the masks.
- Add a first-stage liver segmentation, then segment tumors only inside the liver to reduce false alarms.
- Add test-time augmentation and 3D post-processing of the predictions.

---

## References

- P. Bilic et al., *The Liver Tumor Segmentation Benchmark (LiTS)*, Medical Image Analysis, 2023. <https://arxiv.org/abs/1901.04056>
- O. Ronneberger, P. Fischer, T. Brox, *U-Net: Convolutional Networks for Biomedical Image Segmentation*, MICCAI 2015.
- P. Iakubovskii, *Segmentation Models PyTorch*. <https://github.com/qubvel-org/segmentation_models.pytorch>
- K. He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.

---

## License and Data Terms

- **Code:** add the license of your choice here (for example MIT).
- **Data:** LiTS17 is released under **CC BY-NC-ND 4.0**, which allows non-commercial use with attribution and no derivatives. Please follow these terms and cite the LiTS paper when using the data or models trained on it.
- The trained weights were produced from LiTS data, so the same non-commercial restriction should be respected.

---

**Author:** *[Nitish Kumar]* · *[Haldia Institute of Technology / Information Technology]* · *[2026]*