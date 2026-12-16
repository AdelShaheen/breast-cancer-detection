
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from config import (
    RANDOM_STATE,
    N_SELECTED_FEATURES,
    TARGET_COLUMN
)


def load_data(file_path):
    df = pd.read_csv(file_path)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    return X, y


def create_feature_selector(
    n_features=N_SELECTED_FEATURES
):
    return SelectFromModel(
        estimator=RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=1
        ),
        threshold=-np.inf,
        max_features=n_features
    )


def build_pipeline(
    model,
    use_scaling=False,
    use_feature_selection=False,
    n_features=N_SELECTED_FEATURES
):
    steps = []

    if use_feature_selection:
        steps.append((
            "selector",
            create_feature_selector(n_features)
        ))

    if use_scaling:
        steps.append((
            "scaler",
            StandardScaler()
        ))

    steps.append(("model", model))

    return Pipeline(steps)


def get_selected_features(pipeline, feature_names):
    feature_names = np.asarray(feature_names)

    if "selector" in pipeline.named_steps:
        mask = (
            pipeline.named_steps["selector"]
            .get_support()
        )

        return feature_names[mask].tolist()

    return feature_names.tolist()
