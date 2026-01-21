# MLflow Wine Classification Project 🍷

A simple MLOps project demonstrating MLflow experiment tracking for wine classification using Random Forest Classifier. Everything in **one file** - train, log, and track experiments!

## 📋 Project Overview

This project classifies wine samples into three categories using the UCI Wine dataset and Random Forest Classifier, with comprehensive experiment tracking using MLflow.

### Features
- ✅ **All-in-one script** - training and logging in single file
- ✅ Wine dataset classification with Random Forest
- ✅ MLflow experiment tracking (local and DagsHub)
- ✅ Hyperparameter logging
- ✅ Metrics tracking (accuracy, precision, recall, F1)
- ✅ Model artifact logging
- ✅ Feature importance analysis
- ✅ Confusion matrix logging
- ✅ Multiple experiment runs with different parameters

## 📁 Project Structure

```
MLFlow/
├── src/
│   ├── train.py              # 🔥 All-in-one script (train + log)
│   └── __init__.py
├── mlruns/                   # Local MLflow tracking (auto-generated)
├── requirements.txt          # Project dependencies
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- pip
- Virtual environment (recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd MLFlow
   ```

2. **Create and activate virtual environment**
   ```bash
   # Windows
   python -m venv .venv
   .venv\Scripts\activate

   # Linux/Mac
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

## 🔬 Usage

### Option 1: Local MLflow Tracking (Default)

#### Run Single Experiment

```bash
# Run with default parameters
python src/train.py
```

That's it! The script will:
1. Load wine dataset
2. Train Random Forest model
3. Log everything to MLflow
4. Show results

#### Run Multiple Experiments

```bash
# Run 5 experiments with different hyperparameters
python src/train.py --multiple
```

#### View Results in MLflow UI

```bash
mlflow ui
```

Open browser at: `http://localhost:5000`

### Option 2: DagsHub Remote Tracking

#### Setup DagsHub

1. **Create a DagsHub account** at [dagshub.com](https://dagshub.com)

2. **Create a new repository** named "MLFlow"

3. **Get your credentials** from DagsHub settings

4. **Set environment variables**:

   ```bash
   # Windows PowerShell
   $env:MLFLOW_TRACKING_URI = "https://dagshub.com/YOUR_USERNAME/MLFlow.mlflow"
   $env:MLFLOW_TRACKING_USERNAME = "YOUR_USERNAME"
   $env:MLFLOW_TRACKING_PASSWORD = "YOUR_TOKEN"

   # Linux/Mac
   export MLFLOW_TRACKING_URI="https://dagshub.com/YOUR_USERNAME/MLFlow.mlflow"
   export MLFLOW_TRACKING_USERNAME="YOUR_USERNAME"
   export MLFLOW_TRACKING_PASSWORD="YOUR_TOKEN"
   ```

5. **Run training** (same command):

   ```bash
   python src/train.py
   ```

6. **View results** at: `https://dagshub.com/YOUR_USERNAME/MLFlow`

## 📊 What Gets Logged?

Every experiment automatically logs:

### Parameters
- Number of trees (n_estimators)
- Tree depth (max_depth)
- Split criteria (min_samples_split, min_samples_leaf)
- Test set size

### Metrics
- Train accuracy
- Test accuracy
- Precision (weighted)
- Recall (weighted)
- F1 score (weighted)

### Artifacts
- Trained model (scikit-learn format)
- Feature importance (CSV)
- Confusion matrix (CSV)

### Example Output

```
============================================================
STEP 1: Loading Wine Dataset
============================================================
✓ Dataset loaded: 178 samples, 13 features
✓ Train: 142 samples | Test: 36 samples

============================================================
STEP 2: Training Random Forest Model
============================================================
✓ Training complete!

============================================================
STEP 3: Evaluating Model
============================================================
Test Accuracy:  0.9722
Precision:      0.9733
Recall:         0.9722
F1 Score:       0.9722

============================================================
STEP 4: Logging to MLflow
============================================================
✓ Parameters logged
✓ Metrics logged
✓ Artifacts logged
✓ Model logged
- `train_size`: Training set size
- `test_size_samples`: Test set size

### Metrics
- `train_accuracy`: Training accuracy
- `test_accuracy`: Test accuracy
- `precision`: Weighted precision
- `recall`: Weighted recall
- `f1_score`: Weighted F1 score

### Artifacts
- `random_forest_model`: Trained model (pickled)
- `feature_importance.csv`: Feature importance scores
- `confusion_matrix.csv`: Confusion matrix

## 🎯 Expected Results

With default parameters, you should expect:
- **Test Accuracy**: ~95-98%
- **Training Time**: 1-3 seconds
- **Model Size**: ~1-5 MB (depending on n_estimators)

## � Dataset Information

**Wine Dataset** (UCI Machine Learning Repository)
- **Samples**: 178 wine samples
- **Features**: 13 chemical properties
- **Classes**: 3 wine cultivars
- **Features**: Alcohol, Malic acid, Ash, Alkalinity, Magnesium, Phenols, Flavanoids, etc.

## ⚙️ Advanced: Modify Hyperparameters

Want to experiment with different parameters? Edit the values in [src/train.py](src/train.py):

```python
# In run_single_experiment() function
train_and_log(
    n_estimators=200,      # Change number of trees
    max_depth=15,          # Change tree depth  
    min_samples_split=5,   # Change split criteria
    min_samples_leaf=2,    # Change leaf criteria
    test_size=0.2
)
```

Or add more experiments in `run_multiple_experiments()`!

## 🔗 Useful Links

- [MLflow Documentation](https://mlflow.org/docs/latest/index.html)
- [DagsHub Documentation](https://dagshub.com/docs/)
- [Scikit-learn Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html)
- [UCI Wine Dataset](https://archive.ics.uci.edu/ml/datasets/wine)

---

**Happy Experimenting! 🚀**
