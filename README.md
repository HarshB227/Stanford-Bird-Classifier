# Stanford Dogs Classifier

A deep learning image classifier trained on the [Stanford Dogs Dataset](http://vision.stanford.edu/aditya86/ImageNetDogs/) using transfer learning with MobileNetV2.

## Overview

This project builds a dog breed classifier that:
- Loads the Stanford Dogs dataset automatically via TensorFlow Datasets
- Applies data augmentation (contrast, brightness, saturation)
- Uses MobileNetV2 (pretrained on ImageNet) as the base model
- Fine-tunes the model for improved accuracy
- Visualizes predictions and training history

## Dataset

- **Name:** Stanford Dogs Dataset
- **Source:** Fetched automatically via `tensorflow_datasets`
- **Split:** 80% training / 20% testing
- **Classes:** 120 dog breeds

## Model Architecture

| Layer | Details |
|---|---|
| Base | MobileNetV2 (ImageNet weights, frozen initially) |
| Pooling | GlobalAveragePooling2D |
| Dense | 1024 units, ReLU |
| Dropout | 0.5 |
| Output | `num_classes` units, Softmax |

## Training

- **Phase 1:** Base model frozen, train top layers for 10 epochs (`lr=0.001`)
- **Phase 2:** Fine-tune — unfreeze layers after layer 100, train for 10 more epochs (`lr=1e-5`)
- **Batch size:** 32
- **Loss:** Sparse Categorical Crossentropy
- **Optimizer:** Adam

## Requirements

```bash
pip install tensorflow tensorflow-datasets matplotlib numpy
```

## Usage

```bash
python bird.py
```

The script will:
1. Download the Stanford Dogs dataset (first run only)
2. Train the model in two phases
3. Display prediction samples
4. Plot training/validation accuracy and loss curves

## Output

- Prediction grid showing predicted vs true breed labels
- Training and validation accuracy/loss plots
- Final fine-tuned test accuracy printed to console
