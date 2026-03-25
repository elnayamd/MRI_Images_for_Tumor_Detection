# MRI_Images_for_Tumor_Detection

An end-to-end deep learning project for **binary classification of brain MRI images** into **tumor** and **no tumor** classes. This project covers the full machine learning workflow: data acquisition, dataset inspection, image cleaning, duplicate and near-duplicate handling, preprocessing, model development, transfer learning, hyperparameter tuning, evaluation, model saving, and explainable AI.

## Project Overview

This notebook builds and compares multiple convolutional neural network approaches for detecting brain tumors from MRI scans. The final selected model is a **tuned EfficientNet-B0** model, chosen after comparing scratch CNN baselines, improved CNN variants, and transfer learning pipelines.

## Dataset

- **Dataset Name:** Brain MRI Images for Brain Tumor Detection  
- **Provider:** Navoneel Chakrabarty  
- **Source:** Kaggle  
- **Task:** Binary image classification  
- **Classes:**
  - `yes` → tumor present
  - `no` → no tumor

## Objectives

- Build a reliable binary classifier for MRI tumor detection
- Compare baseline CNN models with transfer learning models
- Reduce data quality risks such as corrupted files, duplicates, and near-duplicates
- Improve performance with preprocessing and hyperparameter tuning
- Interpret model behavior using explainable AI methods such as **Grad-CAM**

## Workflow

### 1. Data Acquisition
- Download dataset from Kaggle in Google Colab
- Extract and verify the dataset folder structure
- Confirm class folders and image counts

### 2. Data Inspection and Cleaning
- Visualize sample MRI images from both classes
- Check for unlabeled files outside class folders
- Detect corrupted images
- Review image sizes and file extensions
- Quarantine exact duplicates
- Detect and inspect near-duplicate images using perceptual hashing

### 3. Preprocessing
- Resize images to a uniform input size
- Normalize pixel values
- Split data into training, validation, and test sets
- Apply data augmentation for better generalization

### 4. Model Development
This project includes several modeling stages:

#### Architecture 1: Scratch CNN
A baseline convolutional neural network built from scratch in PyTorch.

#### Architecture 2: Improved CNN
A stronger custom CNN with architectural improvements over the baseline.

#### Architecture 3: EfficientNet-B0
Transfer learning with pretrained EfficientNet-B0 using ImageNet preprocessing.

#### Architecture 4: EfficientNet-B0 with Official Preprocessing
A refined transfer learning pipeline using EfficientNet’s official preprocessing transforms.

#### Architecture 5: Tuned EfficientNet-B0
Hyperparameter tuning to optimize the final model configuration.

## Final Model

The final selected model is **EfficientNet-B0** with tuned hyperparameters.

### Best Hyperparameters
- **Batch size:** 8
- **Dropout:** 0.2
- **Learning rate:** 0.0003
- **Weight decay:** 0.0005
- **Unfreeze blocks:** 2

### Why this configuration worked well
- Small batch size supported better generalization on a small medical image dataset
- Lower learning rate improved fine-tuning stability
- Moderate weight decay helped reduce overfitting
- Dropout added regularization without hurting learning
- Partial backbone unfreezing balanced transfer learning and adaptation

## Final Test Results

- **Accuracy:** 94.12%
- **F1 Score:** 95.45%
- **ROC-AUC:** 0.9780
- **Confusion Matrix:**
  ```
  [[11, 2],
   [ 0, 21]]
  ```

### Interpretation
- The final model achieved strong overall classification performance
- It produced **no false negatives** on the test set
- High sensitivity makes it especially useful for **screening-oriented tasks**, where missing a tumor case is costly

## Explainable AI

To improve interpretability, the notebook includes **Grad-CAM** analysis.

### Purpose of Grad-CAM
- Highlights image regions influencing the prediction
- Helps verify whether the model is focusing on clinically relevant tumor areas
- Supports trust and transparency in medical AI workflows

The notebook also discusses explainable AI concepts such as:
- Spatial attention
- Pixel attribution
- Model trustworthiness
- Error analysis using TP, TN, FP, and FN groups

## Technologies Used

- **Python**
- **PyTorch**
- **Torchvision**
- **Scikit-learn**
- **NumPy**
- **Pandas**
- **Matplotlib**
- **PIL**
- **ImageHash**
- **Google Colab**
- **Kaggle API**

## Repository Structure

```bash
.
├── Final_MRI.ipynb
├── README.md
├── brain_mri_binary/
│   ├── brain_tumor_dataset/
│   ├── duplicates_quarantine/
│   ├── duplicates_near_quarantine/
│   └── final_model/
│       ├── effnet_b0_tuned_config.json
│       ├── effnet_b0_metrics.json
│       └── README.txt
```

## How to Run

### 1. Clone the repository
```bash
git clone <your-repo-link>
cd <your-repo-folder>
```

### 2. Open in Google Colab or Jupyter Notebook
Upload and open `Final_MRI.ipynb`.

### 3. Install dependencies
```bash
pip install torch torchvision scikit-learn pandas numpy matplotlib pillow imagehash kaggle
```

### 4. Add Kaggle API credentials
Upload your `kaggle.json` file and place it in:
```bash
/root/.kaggle/kaggle.json
```
Then set the correct file permissions.

### 5. Run notebook cells in order
The notebook will:
- download the dataset
- clean and inspect the images
- train multiple models
- evaluate performance
- save the final tuned model and metrics
- generate Grad-CAM visualizations

## Key Contributions

- End-to-end MRI tumor classification pipeline
- Careful dataset quality control
- Baseline-to-transfer-learning model comparison
- Tuned EfficientNet-B0 final model
- Explainable AI with Grad-CAM
- Saved metrics and configuration for reproducibility

## Limitations

- Small binary dataset limits generalizability
- Results are based on a relatively small test set
- This project is for educational and research purposes, not clinical deployment
- External validation on larger datasets is still needed

## Future Improvements

- Test on larger and more diverse MRI datasets
- Add cross-validation and stronger robustness checks
- Compare with additional architectures such as ResNet or ConvNeXt
- Extend to multi-class brain tumor classification
- Add more explainability methods such as SHAP or Integrated Gradients
- Package the trained model into a simple web app for demonstration
