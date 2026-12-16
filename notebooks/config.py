
from sklearn.model_selection import StratifiedKFold

RANDOM_STATE = 42
N_SPLITS = 5
N_SELECTED_FEATURES = 12

TARGET_COLUMN = "diagnosis"

CLASS_NAMES = {
    0: "Benign",
    1: "Malignant"
}

def get_cv():
    return StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )
