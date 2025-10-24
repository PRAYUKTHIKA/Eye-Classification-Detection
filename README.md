# Eye Disease Classification Model

This project implements a deep learning model to classify eye diseases from retinal images. The model can identify four classes of eye conditions:
- Normal
- Cataract
- Glaucoma
- Diabetic Retinopathy

## Model Improvements

The implemented model includes several improvements for better accuracy:

1. **ResNet50 Architecture**: Uses a pre-trained ResNet50 model as the backbone, which is effective for medical image classification.
2. **Data Augmentation**: Implements horizontal flips, rotations, and color jittering to increase the diversity of training samples.
3. **Transfer Learning**: Freezes early layers of the pre-trained model to prevent overfitting while fine-tuning later layers.
4. **Dropout Layers**: Added to reduce overfitting during training.
5. **Learning Rate Scheduling**: Reduces learning rate when validation loss plateaus.
6. **Proper Normalization**: Uses ImageNet mean and standard deviation for better convergence.
7. **Train/Validation Split**: Uses 80/20 split for proper evaluation.

## How to Run

1. Make sure you have Python installed with PyTorch, torchvision, and other required packages.
2. Simply double-click the `run_eye_disease_classifier.bat` file to start training.
3. Alternatively, run the model directly with:
   ```
   python eye_disease_classifier.py
   ```

## Output Files

The model will generate several output files:
- `best_eye_disease_model.pth`: The best model weights saved during training
- `confusion_matrix.png`: Visualization of model performance across classes
- `training_history.png`: Plots of training and validation accuracy/loss

## Expected Results

The model is expected to achieve:
- Accuracy: ~90-95% on the validation set
- Good balance between precision and recall across all classes
- Effective identification of pathological conditions

The training process will display progress, metrics, and final evaluation results in the console.