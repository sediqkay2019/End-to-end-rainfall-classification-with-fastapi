# Import necessary libraries
import joblib
import pandas as pd
from imblearn.combine import SMOTEENN
from catboost import CatBoostClassifier
from rainfall_preprocessing_pipeline import (
    prepare_dataset, create_preprocessing_pipeline,
    run_feature_selection_rfe, build_classification_pipeline)


# Oversample the minority class

ada = SMOTEENN(random_state=42, sampling_strategy=0.7)

# -----------------------------
# Main Training Script
# -----------------------------


def main():
    # Load dataset
    df = pd.read_csv(
        'https://raw.githubusercontent.com/Chando0185/rainfall_prediction_mlflow_python/refs/heads/main/Rainfall.csv')

    # Prepare data
    X_train, X_test, y_train, y_test, num_cols, cat_cols, le = prepare_dataset(
        df)

    # Preprocessor
    preprocessor = create_preprocessing_pipeline(num_cols, cat_cols)

    # Resampling
    ada = SMOTEENN(random_state=42, sampling_strategy=0.7)

    # Feature Selection (fit separately to pass into pipeline)
    _, feature_selector = run_feature_selection_rfe(X_train, y_train)

    # Model
    best_params = {
        # replace with tuned hyperparams from Optuna
        'iterations': 204,
        'depth': 10,
        'learning_rate': 0.2537256098904227,
        'l2_leaf_reg': 0.1523369716116791
    }
    final_model = CatBoostClassifier(random_state=42, verbose=0, **best_params)

    # Build complete pipeline
    complete_pipeline = build_classification_pipeline(
        preprocessor=preprocessor,
        feature_selector=feature_selector,
        model=final_model,
        resampling_strategy=ada
    )

    # Train
    complete_pipeline.fit(X_train, y_train)

    # Save trained pipeline
    joblib.dump(complete_pipeline, "rainfall_model.pkl")
    print("Model training complete. Saved as rainfall_model.pkl")

    # Example prediction on new data
    data = {
        "day": [1, 2, 3, 4, 5],
        "pressure": [1025.9, 1022.0, 1019.7, 1018.9, 1015.9],
        "maxtemp": [19.9, 21.7, 20.3, 22.3, 21.3],
        "temparature": [18.3, 18.9, 19.3, 20.6, 20.7],
        "mintemp": [16.8, 17.2, 18.0, 19.1, 20.2],
        "dewpoint": [13.1, 15.6, 18.4, 18.8, 19.9],
        "humidity": [72, 81, 95, 90, 95],
        "cloud": [49, 83, 91, 88, 81],
        "rainfall": ["yes", "yes", "yes", "yes", "yes"],  # categorical
        "sunshine": [9.3, 0.6, 0.0, 1.0, 0.0],
        "winddirection": [80.0, 50.0, 40.0, 50.0, 40.0],
        "windspeed": [26.3, 15.3, 14.2, 16.9, 13.7],
    }

    # Create DataFrame
    df_sample = pd.DataFrame(data)

    # Make predictions
    predictions = complete_pipeline.predict(df_sample)
    print("Predictions on sample data:", predictions)


if __name__ == "__main__":
    main()
