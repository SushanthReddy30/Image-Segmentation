# Image Classification and Segmentation

This repository contains Python scripts for binary image classification and multi-class image segmentation using deep learning. The projects leverage TensorFlow to detect and segment defects in images, utilizing CNN and U-Net architectures for robust performance.

## Projects Overview

1. **Binary Image Classification**
   - Implements a convolutional neural network (CNN) with three convolutional layers (32, 64, 128 filters), max-pooling, and dropout (0.5) to classify images as Positive (defective) or Negative (non-defective) from the `DD_CNN` dataset.
   - Employs `ImageDataGenerator` for data augmentation (rotation, shear, zoom, flips) and preprocessing, resizing RGB images to 224x224 with normalization (1./255).
   - Trained with Adam optimizer (learning rate 0.001), categorical cross-entropy loss, and callbacks (EarlyStopping, ReduceLROnPlateau) to optimize performance. Visualizes training/validation accuracy/loss and evaluates test set performance using accuracy, precision, recall, F1-score, and confusion matrix.

2. **Multi-Class Image Segmentation**
   - Builds a U-Net model with a contracting path (16 to 256 filters) and expansive path using skip connections for pixel-wise segmentation of defects into five classes (No defect, Class 1-4).
   - Processes run-length encoded (RLE) masks from a custom dataset, resizing grayscale images to 256x256 and converting masks to one-hot encoded format. Applies synchronized data augmentation for images and masks via `ImageDataGenerator`.
   - Trained with Adam optimizer, categorical cross-entropy loss, and evaluated using Mean IoU. Visualizes input images, ground truth masks, and predicted masks with jet colormap for class differentiation. Saves the model in Keras format for reuse.

## Compatible Datasets
- **Binary Classification**:
  - **Concrete Crack Images for Classification**: Available on [Kaggle](https://www.kaggle.com/datasets/arnavr10880/concrete-and-pavement-crack-images). Contains Positive (cracked) and Negative (non-cracked) concrete images, suitable for binary classification.
  - **Surface Crack Detection**: Available on [Kaggle](https://www.kaggle.com/datasets/arunrk7/surface-crack-detection). Includes labeled Positive and Negative images for defect detection.
- **Multi-Class Segmentation**:
  - **Severstal: Steel Defect Detection**: Available on [Kaggle](https://www.kaggle.com/c/severstal-steel-defect-detection/data). Provides steel images with RLE-encoded masks for four defect classes, compatible with the U-Net segmentation pipeline.
  - **COCO Dataset (Subset)**: Available on [COCO](https://cocodataset.org/). Select a subset with multi-class segmentation masks, adaptable with preprocessing to match the 256x256 input size.

## Dependencies
- Python 3.11.0
- TensorFlow, Keras, NumPy, Pandas, OpenCV, Scikit-learn, Matplotlib

## Instructions
- Install dependencies:
  ```bash
  pip install numpy pandas opencv-python scikit-learn keras tensorflow matplotlib
