# Fruit Image Classification CNN

This repository contains a Convolutional Neural Network (CNN) built with **TensorFlow/Keras** for classifying fruit images into four categories: **apple, banana, mixed, and orange**. The project also includes automated image augmentation to enhance the dataset and improve model generalization.

---

## **Project Features**

- **Data Augmentation**
  - Generates additional images for underrepresented classes.
  - Supports rotation, width/height shifts, zoom, shear, flips, and brightness adjustments.
  - Helps improve model robustness on small datasets.

- **CNN Architecture**
  - Four convolutional layers with increasing filters: 32 → 64 → 128 → 256.
  - MaxPooling after each convolutional layer.
  - GlobalAveragePooling for feature aggregation.
  - Fully connected layers with **Dropout** (0.4) for regularization.
  - Softmax output layer for 4-class classification.

- **Training & Evaluation**
  - Train/validation split: 70/30.
  - **EarlyStopping** to prevent overfitting.
  - **ModelCheckpoint** to save the best model based on validation accuracy.
  - Supports evaluation on a separate test set.
  - Training metrics are visualized with loss and accuracy plots.

- **Dependencies**
  - Python ≥ 3.10
  - TensorFlow ≥ 2.12
  - NumPy
  - Matplotlib
  - PIL (Pillow)

---

## **Directory Structure**
```
├── Train_final/ # Training images (augmented if needed)
│ ├── apple/
│ ├── banana/
│ ├── mixed/
│ └── orange/
├── test/ # Test images
├── main.py # Main training and evaluation script
├── README.md # Project summary
└── best_model.h5 # Saved best model (after training)
```
## **Usage**

1. **Install dependencies**:
```bash
pip install tensorflow numpy matplotlib pillow
Run the training script:
python main.py
```
Monitor training:
Training and validation loss/accuracy plots will be displayed.

The best model is automatically saved as best_model.h5.

Evaluate on test set
Test accuracy is printed at the end of training.
Test data should be placed in the test/ directory, organised by class.

### Results
Achieved high classification accuracy with robust augmentation at 91.67%

Model is capable of handling variations in rotation, scale, brightness, and position.

<img width="800" height="500" alt="Accuracy" src="https://github.com/user-attachments/assets/3db8c749-f84a-4d2a-a863-35821c96ee06" />
<img width="800" height="500" alt="Figure_1" src="https://github.com/user-attachments/assets/3e48bda5-d2d5-4c87-881d-71e0cbc7c610" />
<img width="976" height="104" alt="image" src="https://github.com/user-attachments/assets/63041d5e-7dc8-4c95-b0c2-cacd0656e5b1" />



Future Improvements
Explore advanced augmentation: CutMix, MixUp, or RandomErasing.

Fine-tune learning rate or optimizer parameters.

Experiment with deeper architectures or pre-trained CNN backbones (e.g., ResNet, EfficientNet).
