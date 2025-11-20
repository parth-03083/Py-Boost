import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from py_boost import CUDA_FOUND

if CUDA_FOUND:
    from py_boost import GradientBoosting


@pytest.mark.skipif(not CUDA_FOUND, reason="No CUDA device found")
def test_sklearn_compatibility():
    # Create a synthetic dataset
    X, y = make_regression(n_samples=100, n_features=10, random_state=42)

    # Create a GradientBoosting instance
    gb = GradientBoosting(loss='mse', metric='rmse')

    # Test the fit and predict methods
    gb.fit(X, y)
    y_pred = gb.predict(X)
    assert y_pred.shape == y.shape

    # Test the fit_transform method
    y_transformed = gb.fit_transform(X, y)
    assert y_transformed.shape == y.shape

    # Test the pipeline compatibility
    pipeline = Pipeline([('gb', gb)])
    pipeline.fit(X, y)
    y_pred_pipeline = pipeline.predict(X)
    assert y_pred_pipeline.shape == y.shape

    # Test the GridSearchCV compatibility
    param_grid = {'gb__ntrees': [10, 20]}
    grid_search = GridSearchCV(pipeline, param_grid, cv=3)
    grid_search.fit(X, y)
    y_pred_grid = grid_search.predict(X)
    assert y_pred_grid.shape == y.shape
