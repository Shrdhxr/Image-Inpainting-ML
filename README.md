# Image Inpainting Using Machine Learning

---

## Project Overview

This mini project focuses on restoring missing pixel information in images using machine learning classifiers. The goal was to investigate how different ML models perform in predicting the colors of missing pixels for both linearly and non-linearly separable images.  

The project was conducted as part of the *Introduction to Machine Learning* course during my exchange semester at THWS. It allowed me to apply theoretical ML concepts in a practical setting and gain hands-on experience with data preprocessing, model training, evaluation, and hyperparameter tuning. Libraries used were Numpy, Pillow(PIL) & scikit-learn. 

---

## Project Goal

- Restore missing colors in images based on partially available colored pixels.
- Compare the performance of various classifiers in terms of accuracy, precision, recall, and visual reconstruction quality.
- Explore model selection techniques and sensitivity analysis for training/testing splits.

---

## Technical Aim

The project focuses on:

- Preparing datasets from manually created images (`data1.png` and `data2.png`) with linearly and non-linearly separable points.
- Applying classifiers from three categories:
  1. **Bayesian classifiers**  
  2. **Artificial Neural Networks (ANN)**  
  3. **Ensemble Methods (Random Forests)**  
- Evaluating models using:
  - Accuracy
  - Precision
  - Recall
  - Cross-validation
- Hyperparameter tuning via:
  - Manual adjustments
  - GridSearchCV for optimal parameters
- Predicting missing pixels and generating reconstructed images.

---

## Dataset Preparation

- Two datasets were manually generated using **MS Paint**, each 100 x 100 pixels.
  - **data1.png:** Linearly separable points (~263 colored pixels).  
  - **data2.png:** Non-linearly separable points (~631 colored pixels).  
- Images were converted into structured tabular data where:
  - Features = pixel coordinates `(x, y)`
  - Target = pixel color (encoded as an integer)

```python
from PIL import Image
import numpy as np

def rgb_to_int(r, g, b):
    return (r << 16) + (g << 8) + b

def read_data(filename):
    x, y = [], []
    back_color = rgb_to_int(255, 255, 255)
    image = Image.open(filename)
    width, height = image.size
    pixels = image.load()
    for i in range(width):
        for j in range(height):
            r, g, b = pixels[i, j]
            color = rgb_to_int(r, g, b)
            if color != back_color:
                x.append([i, j])
                y.append(color)
    return x, y

x1, y1 = read_data('data1.png')
x2, y2 = read_data('data2.png')

```

### Linearly Separable Dataset:

<img width="64" height="64" alt="data2" src="https://github.com/user-attachments/assets/3b434cd5-87af-46f9-8ed0-0c151ca35728" />

### Non-linearly Separable Dataset:

<img width="64" height="64" alt="data1" src="https://github.com/user-attachments/assets/8f858f8b-9d80-4d07-8f60-74cd33a8f37c" />

---

### Observations on Classifiers

- **Bayesian Classifier**: Fast and effective for linearly separable data; struggles with non-linear patterns.
- **ANN (MLPClassifier)**: Handles non-linear patterns well; requires careful hyperparameter tuning and sufficient iterations.
- **Random Forest**: Robust and accurate on both datasets; less sensitive to overfitting, performs well with default and tuned hyperparameters.
- **General**: Cross-validation and grid search were essential for reliable evaluation and parameter selection.

## Results

### Bayesian Classifier
Linearly Separable Image:

<img width="64" height="64" alt="gnb_data1" src="https://github.com/user-attachments/assets/4f847966-3053-46d0-abc3-952466fab3e2" />

Non-linearly Separable Image:

<img width="64" height="64" alt="gnb_data2" src="https://github.com/user-attachments/assets/cac196ed-44b6-4039-9ac7-3f30f243f126" />

---

### ANN
Linearly Separable Image:

<img width="64" height="64" alt="ann_data1" src="https://github.com/user-attachments/assets/3b7cbfb6-edca-4b68-a48c-c856a28abc0d" />

Linearly Separable Image (Best Prediction):

<img width="64" height="64" alt="ann_best_predicted_1" src="https://github.com/user-attachments/assets/6418c1c4-a3af-4ffc-a944-a6b98792ead3" />

Non-linearly Separable Image:

<img width="64" height="64" alt="ann_data2" src="https://github.com/user-attachments/assets/9bcb6332-34aa-45d7-8cec-6f6eaf105b25" />

Non-linearly Separable Image (Best Prediction):

<img width="64" height="64" alt="ann_best_predicted_2" src="https://github.com/user-attachments/assets/23fd0990-9fc9-403b-89f6-c6a5b617d88e" />

---

### Random Forest
Linearly Separable Image:

<img width="64" height="64" alt="rf_data1" src="https://github.com/user-attachments/assets/4345a199-23a3-4546-a3b8-ff27c260ac3b" />

Linearly Separable Image (Best Prediction):

<img width="64" height="64" alt="rf_best_predicted_1" src="https://github.com/user-attachments/assets/e0e7a98f-9728-4698-9afd-e93e87f5fdb4" />

Non-linearly Separable Image:

<img width="64" height="64" alt="rf_data2" src="https://github.com/user-attachments/assets/b45db258-3a40-45bf-ac32-e9d2fd05295c" />

Non-linearly Separable Image (Best Prediction):

<img width="64" height="64" alt="rf_best_predicted_2" src="https://github.com/user-attachments/assets/d957b17c-3253-421d-b0c4-92c0c3a5fcd2" />
