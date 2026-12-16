"""Shared evaluation helpers for WDBC course project."""
import os
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, make_scorer, ConfusionMatrixDisplay, RocCurveDisplay)
from sklearn.model_selection import cross_validate
from config import get_cv

SCORING = {
    'accuracy': 'accuracy',
    'precision': make_scorer(precision_score, pos_label=1, zero_division=0),
    'sensitivity': make_scorer(recall_score, pos_label=1, zero_division=0),
    'specificity': make_scorer(recall_score, pos_label=0, zero_division=0),
    'f1': make_scorer(f1_score, pos_label=1, zero_division=0),
    'roc_auc': 'roc_auc',
}

def calculate_metrics(y_true, y_pred, y_score=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    metrics = dict(accuracy=accuracy_score(y_true,y_pred), precision=precision_score(y_true,y_pred,zero_division=0), sensitivity=recall_score(y_true,y_pred,zero_division=0), specificity=tn/(tn+fp) if tn+fp else 0, f1=f1_score(y_true,y_pred,zero_division=0), true_negatives=int(tn), false_positives=int(fp), false_negatives=int(fn), true_positives=int(tp))
    if y_score is not None:
        metrics['roc_auc'] = roc_auc_score(y_true,y_score)
    return metrics

def evaluate_cv(pipeline, X, y, model_name, experiment_name):
    cv_results = cross_validate(pipeline, X, y, cv=get_cv(), scoring=SCORING, return_train_score=True, n_jobs=1, error_score='raise')
    summary = dict(model=model_name, experiment=experiment_name)
    for metric in SCORING:
        scores = cv_results[f'test_{metric}']
        summary[f'cv_{metric}_mean'] = np.mean(scores)
        summary[f'cv_{metric}_std'] = np.std(scores)
    summary['train_f1_mean'] = np.mean(cv_results['train_f1'])
    summary['fit_time_mean_sec'] = np.mean(cv_results['fit_time'])
    summary['fit_time_std_sec'] = np.std(cv_results['fit_time'])
    summary['cv_total_fit_time_sec'] = np.sum(cv_results['fit_time'])
    return summary, cv_results

def measure_training_time(pipeline, X, y):
    fitted_pipeline = clone(pipeline)
    start = time.perf_counter()
    fitted_pipeline.fit(X,y)
    return fitted_pipeline, time.perf_counter()-start

def measure_inference_time(fitted_pipeline, X, repeats=100):
    if repeats < 1 or len(X) == 0:
        raise ValueError('Require nonempty X and positive repeats')
    fitted_pipeline.predict(X)
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fitted_pipeline.predict(X)
        times.append(time.perf_counter()-start)
    median_time = np.median(times)
    return {'batch_inference_ms':median_time*1000,'inference_per_sample_ms':median_time*1000/len(X)}

def save_model_and_measure_size(fitted_pipeline, file_path):
    joblib.dump(fitted_pipeline,file_path,compress=0)
    size_bytes = os.path.getsize(file_path)
    return {'model_size_bytes':size_bytes,'model_size_kb':size_bytes/1024}

def get_positive_scores(pipeline, X):
    if hasattr(pipeline,'predict_proba'):
        index = list(pipeline.classes_).index(1)
        return pipeline.predict_proba(X)[:,index]
    if hasattr(pipeline,'decision_function'):
        scores = pipeline.decision_function(X)
        return scores if pipeline.classes_[1] == 1 else -scores
    raise ValueError('Model must expose probabilities or decision scores')

def evaluate_test(fitted_pipeline, X_test, y_test):
    return calculate_metrics(y_test, fitted_pipeline.predict(X_test), get_positive_scores(fitted_pipeline,X_test))

def plot_confusion(y_true, y_pred, model_name):
    disp = ConfusionMatrixDisplay.from_predictions(y_true,y_pred,labels=[0,1],display_labels=['Benign','Malignant'],cmap='Blues')
    disp.ax_.set_title(f'{model_name} - Confusion matrix')
    return disp.ax_

def plot_roc(y_true, y_score, model_name, ax=None):
    return RocCurveDisplay.from_predictions(y_true,y_score,name=model_name,ax=ax).ax_
