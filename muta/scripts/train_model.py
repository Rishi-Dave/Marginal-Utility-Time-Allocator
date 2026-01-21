"""Train utility prediction model using LightGBM."""

import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pickle
import json
from pathlib import Path

from muta.ml.features import FeatureEngineer

def train_model():
    """Train and evaluate model."""

    print("\n" + "=" * 60)
    print("TRAINING UTILITY PREDICTION MODEL...")
    print("=" * 60)

    #Load data
    print("\n1. Loading data...")
    df = pd.read_csv("data/raw/synthetic_training.csv")
    print(f"Loaded {len(df)} training examples")

    #Feature engineering
    print("\n2. Feature engineering...")
    feature_engineer = FeatureEngineer()
    X, y = feature_engineer.create_training_data(df)
    print(f"    Features: {X.shape}")
    print(f"    Target: {y.shape}")

    #Split data
    print("\n3. Splitting data...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"    Training: {len(X_train)} examples")
    print(f"    Testing: {len(X_test)} examples")

    #Train model
    print("\n4. Training model...")
    model = LGBMRegressor(
        objective='regression',
        metric='rmse',
        boosting_type='gbdt',
        num_leaves=31,
        max_depth = 6,
        learning_rate = 0.05,
        n_estimators = 200,
        min_child_samples = 20,
        subsample = 0.8,
        colsample_bytree = 0.8,
        reg_alpha = 0.01,
        reg_lambda = 0.1,
        random_state = 42,
        verbose = -1
    )
    model.fit(X_train, y_train)
    print("Model trained successfully")

    #Evaluate model
    print("\n5. Evaluating model...")
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
    rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
    mae_train = mean_absolute_error(y_train, y_pred_train)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    print(f"    Training Metrics:")
    print(f"        RMSE: {rmse_train:.3f}")
    print(f"        MAE: {mae_train:.3f}")
    print(f"        R2: {r2_train:.3f}")
    print(f"    Testing Metrics:")
    print(f"        RMSE: {rmse_test:.3f}")
    print(f"        MAE: {mae_test:.3f}")
    print(f"        R2: {r2_test:.43}")

    if rmse_test < 10 and mae_test < 6:
        print("\n Model meets performance targets!")
    else:
        print("\n Model does not meet performance targets. Please investigate!")

    #Feature importance
    print("\n6. Feature importance (top 10):")
    importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values(by='importance', ascending=False)
    
    for idx, row in importance.head(10).iterrows():
        print(f"    {row['feature']:30s}: {row['importance']:.3f}")

    #Save model
    print("\n7. Saving model...")
    Path("data/models").mkdir(parents=True, exist_ok=True)

    with open("data/models/model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("Model saved to data/models/model.pkl")

    #save metrics
    metrics = {
        'rmse_train': rmse_train,
        'mae_train': mae_train,
        'r2_train': r2_train,
        'rmse_test': rmse_test,
        'mae_test': mae_test,
        'r2_test': r2_test
    }
    with open("data/models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Metrics saved to data/models/metrics.json")

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    train_model()