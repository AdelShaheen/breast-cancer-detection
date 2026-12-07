import numpy as np
import pandas as pd

def validate_inputs(values, metadata):
    names = metadata['feature_names']
    if len(names) != 30 or len(set(names)) != 30 or set(values) != set(names):
        raise ValueError('Exactly 30 expected features are required.')
    try:
        array = np.array([values[n] for n in names], dtype=float)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('All measurements must be numeric.') from exc
    if not np.isfinite(array).all() or (array < 0).any():
        raise ValueError('Measurements must be finite and nonnegative.')
    stats = metadata['feature_statistics']
    outside = [n for n, v in zip(names, array) if not stats[n]['min'] <= v <= stats[n]['max']]
    return pd.DataFrame([array], columns=names), outside

def classify(model, frame):
    label = int(model.predict(frame)[0])
    score = float(np.asarray(model.decision_function(frame)).ravel()[0])
    if label not in (0, 1) or not np.isfinite(score):
        raise ValueError('Invalid model output.')
    return label, score
