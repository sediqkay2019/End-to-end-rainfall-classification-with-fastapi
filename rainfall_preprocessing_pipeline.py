#

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import RFECV
from sklearn.ensemble import RandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.combine import SMOTEENN
from catboost import CatBoostClassifier


# -----------------------------
# Dataset Preparation
# -----------------------------
def prepare_dataset(df, target_col="rainfall", drop_cols=None, test_size=0.2, random_state=42):
    df = df.copy()
    df.columns = df.columns.str.strip()

    if drop_cols is None:
        drop_cols = ["day"]
    df = df.drop(
        columns=[col for col in drop_cols if col in df.columns], errors="ignore")

    df = df.sample(frac=1, random_state=random_state).reset_index(drop=True)

    label_encoder = None
    if df[target_col].dtype == "object":
        label_encoder = LabelEncoder()
        df[target_col] = label_encoder.fit_transform(df[target_col])

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    numerical_cols = X.select_dtypes(
        include=["int64", "float64"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()

    return X_train, X_test, y_train, y_test, numerical_cols, categorical_cols, label_encoder


# -----------------------------
# Preprocessing
# -----------------------------
def create_preprocessing_pipeline(num_cols, cat_cols):
    numerical_transformer = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5)),
        ('scaler', MinMaxScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(drop='first',
         sparse_output=False, handle_unknown='ignore'))
    ])

    preproc_pipe = ColumnTransformer(transformers=[
        ('num', numerical_transformer, num_cols),
        ('cat', categorical_transformer, cat_cols)
    ], remainder='passthrough')

    return preproc_pipe


# -----------------------------
# Feature Selection
# -----------------------------
def run_feature_selection_rfe(X, y, estimator=None, step=1, cv=5, scoring="f1"):
    if estimator is None:
        estimator = RandomForestClassifier(random_state=42)

    selector = RFECV(estimator=estimator, step=step,
                     cv=cv, scoring=scoring, n_jobs=-1)
    selector.fit(X, y)

    X_selected = X.loc[:, selector.get_support()]
    return X_selected, selector


# -----------------------------
# Pipeline Builder
# -----------------------------
def build_classification_pipeline(preprocessor, feature_selector, model, resampling_strategy=None):
    steps = [('preprocessor', preprocessor)]
    if resampling_strategy is not None:
        steps.append(('resampler', resampling_strategy))
    steps.extend([
        ('feature_selection', feature_selector),
        ('model', model)
    ])
    return ImbPipeline(steps=steps)
