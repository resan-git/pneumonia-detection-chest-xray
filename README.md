# Pneumonia Detection from Chest X-ray

## Overview
This project detects pneumonia from chest X-ray images using deep learning. It is designed as an academic project to showcase medical image classification.

## Motivation
Manual interpretation of chest X-rays is time-consuming and prone to error. Automating this process can help clinicians make faster, more accurate diagnoses.

## Dataset
- Chest X-ray Images (Pneumonia)
- Source: [Kaggle](https://www.kaggle.com/paultimothymooney/chest-xray-pneumonia)
- Only sample images are included for demonstration.

## Methodology
1. Preprocessing X-ray images
2. Training CNN model for binary classification (Normal vs Pneumonia)
3. Evaluation using accuracy, precision, recall, and F1-score

## Results
Sample predictions:

![Normal](results/sample_predictions/normal_correct.png)
![Pneumonia](results/sample_predictions/pneumonia_correct.png)

## Limitations
- Small dataset
- Not clinically validated
- Performance depends on image quality

## Future Work
- Use transfer learning models (ResNet, EfficientNet)
- Data augmentation for robustness
- Multi-class classification for other lung diseases

## Disclaimer
This project is for academic purposes only. Not for clinical use.
