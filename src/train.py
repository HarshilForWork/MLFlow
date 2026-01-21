"""
Wine Classification with Random Forest and MLflow Tracking
All-in-one script: Load data, train model, log with MLflow
"""
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import pandas as pd
import os


# ============================================================================
# CONFIGURATION
# ============================================================================

# For DagsHub tracking, set these environment variables:
# $env:MLFLOW_TRACKING_URI = "https://dagshub.com/YOUR_USERNAME/MLFlow.mlflow"
# $env:MLFLOW_TRACKING_USERNAME = "YOUR_USERNAME"
# $env:MLFLOW_TRACKING_PASSWORD = "YOUR_TOKEN"

EXPERIMENT_NAME = "wine_classification"
RANDOM_STATE = 42


# ============================================================================
# MAIN TRAINING AND LOGGING
# ============================================================================

def train_and_log(n_estimators=100, max_depth=None, min_samples_split=2, 
                  min_samples_leaf=1, test_size=0.2, run_name=None):
    """
    Complete pipeline: Load data, train model, log everything to MLflow
    """
    
    with mlflow.start_run(run_name=run_name):
        
        print("\n" + "="*60)
        print("STEP 1: Loading Wine Dataset")
        print("="*60)
        
        # Load wine dataset
        wine = load_wine()
        X = pd.DataFrame(wine.data, columns=wine.feature_names)
        y = pd.Series(wine.target, name='target')
        
        print(f"✓ Dataset loaded: {len(X)} samples, {len(X.columns)} features")
        print(f"✓ Classes: {wine.target_names}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
        )
        
        print(f"✓ Train: {len(X_train)} samples | Test: {len(X_test)} samples")
        
        # ====================================================================
        print("\n" + "="*60)
        print("STEP 2: Training Random Forest Model")
        print("="*60)
        
        # Create and train model
        rf_model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
        
        print(f"Training with {n_estimators} trees...")
        rf_model.fit(X_train, y_train)
        print("✓ Training complete!")
        
        # Make predictions
        y_pred_train = rf_model.predict(X_train)
        y_pred_test = rf_model.predict(X_test)
        
        # ====================================================================
        print("\n" + "="*60)
        print("STEP 3: Evaluating Model")
        print("="*60)
        
        # Calculate metrics
        train_accuracy = accuracy_score(y_train, y_pred_train)
        test_accuracy = accuracy_score(y_test, y_pred_test)
        precision = precision_score(y_test, y_pred_test, average='weighted')
        recall = recall_score(y_test, y_pred_test, average='weighted')
        f1 = f1_score(y_test, y_pred_test, average='weighted')
        
        print(f"Train Accuracy: {train_accuracy:.4f}")
        print(f"Test Accuracy:  {test_accuracy:.4f}")
        print(f"Precision:      {precision:.4f}")
        print(f"Recall:         {recall:.4f}")
        print(f"F1 Score:       {f1:.4f}")
        
        # ====================================================================
        print("\n" + "="*60)
        print("STEP 4: Logging to MLflow")
        print("="*60)
        
        # Log parameters
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth if max_depth else "None")
        mlflow.log_param("min_samples_split", min_samples_split)
        mlflow.log_param("min_samples_leaf", min_samples_leaf)
        mlflow.log_param("test_size", test_size)
        
        # Log metrics
        mlflow.log_metric("train_accuracy", train_accuracy)
        mlflow.log_metric("test_accuracy", test_accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)
        
        # Log feature importance
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': rf_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        feature_importance.to_csv('feature_importance.csv', index=False)
        mlflow.log_artifact('feature_importance.csv')
        os.remove('feature_importance.csv')
        
        # Log confusion matrix
        cm = confusion_matrix(y_test, y_pred_test)
        cm_df = pd.DataFrame(cm, 
                            index=[f'True_{name}' for name in wine.target_names],
                            columns=[f'Pred_{name}' for name in wine.target_names])
        cm_df.to_csv('confusion_matrix.csv')
        mlflow.log_artifact('confusion_matrix.csv')
        os.remove('confusion_matrix.csv')
        
        # Log model
        mlflow.sklearn.log_model(rf_model, "model")
        
        print("✓ Parameters logged")
        print("✓ Metrics logged")
        print("✓ Artifacts logged")
        print("✓ Model logged")
        print(f"\nRun ID: {mlflow.active_run().info.run_id}")
        
        # Top 3 features
        print("\n" + "="*60)
        print("Top 3 Important Features:")
        print("="*60)
        for idx, row in feature_importance.head(3).iterrows():
            print(f"{row['feature']:<30} {row['importance']:.4f}")
        
        return test_accuracy


# ============================================================================
# EXPERIMENT RUNNERS
# ============================================================================

def run_single_experiment():
    """Run a single experiment with default parameters"""
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    print("\n" + "🍷 "*20)
    print("Wine Classification with MLflow")
    print("🍷 "*20)
    
    train_and_log(
        n_estimators=100,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        test_size=0.2,
        run_name="baseline_model"
    )
    
    print("\n✅ Experiment completed!")
    print("View results: mlflow ui")


def run_multiple_experiments():
    """Run multiple experiments with different hyperparameters"""
    mlflow.set_experiment(EXPERIMENT_NAME + "_grid_search")
    
    print("\n" + "🔬 "*20)
    print("Running Multiple Experiments")
    print("🔬 "*20)
    
    experiments = [
        {"name": "baseline", "n_estimators": 100, "max_depth": None},
        {"name": "shallow_trees", "n_estimators": 100, "max_depth": 5},
        {"name": "deep_trees", "n_estimators": 100, "max_depth": 20},
        {"name": "more_trees", "n_estimators": 200, "max_depth": 10},
        {"name": "regularized", "n_estimators": 150, "max_depth": 10, 
         "min_samples_split": 5, "min_samples_leaf": 2},
    ]
    
    results = []
    for i, exp in enumerate(experiments, 1):
        print(f"\n[{i}/{len(experiments)}] Running: {exp['name']}")
        print("-"*60)
        
        accuracy = train_and_log(
            n_estimators=exp.get("n_estimators", 100),
            max_depth=exp.get("max_depth", None),
            min_samples_split=exp.get("min_samples_split", 2),
            min_samples_leaf=exp.get("min_samples_leaf", 1),
            run_name=exp["name"]
        )
        
        results.append({"name": exp["name"], "accuracy": accuracy})
    
    # Print summary
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    for r in sorted(results, key=lambda x: x["accuracy"], reverse=True):
        print(f"{r['name']:<20} {r['accuracy']:.4f}")
    
    print("\n✅ All experiments completed!")
    print("View results: mlflow ui")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    import sys
    
    # Check for command line argument
    if len(sys.argv) > 1 and sys.argv[1] == "--multiple":
        run_multiple_experiments()
    else:
        run_single_experiment()
    
    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("="*60)
    print("1. View results locally:  mlflow ui")
    print("2. For DagsHub tracking, set these environment variables:")
    print("   $env:MLFLOW_TRACKING_URI = 'https://dagshub.com/USERNAME/MLFlow.mlflow'")
    print("   $env:MLFLOW_TRACKING_USERNAME = 'YOUR_USERNAME'")
    print("   $env:MLFLOW_TRACKING_PASSWORD = 'YOUR_TOKEN'")
    print("3. Run multiple experiments:  python src/train.py --multiple")
    print("="*60 + "\n")
