"""Baselines under grouped cross-validation (fitting runs)."""
import numpy as np
import pytest

from gnn_interp.baselines import crv_matrix, crv_matrix_fit_predict, graph_size_baseline, operand_baseline
from gnn_interp.train import grouped_cv

pytestmark = pytest.mark.slow


def test_crv_baseline(crv_dataset):
    y = np.array([d.y.item() for d in crv_dataset]).astype(int)
    groups = [d.problem_id for d in crv_dataset]
    rows, preds = grouped_cv(y, groups, crv_matrix_fit_predict(crv_matrix(crv_dataset), y), n_folds=3, seeds=[0])
    assert np.isfinite(preds[0]).all() and np.mean([r["auroc"] for r in rows]) > 0.8


@pytest.mark.parametrize("baseline", [graph_size_baseline, operand_baseline])
def test_baselines_give_probabilities(crv_dataset, baseline):
    y, groups = [d.y.item() for d in crv_dataset], [d.problem_id for d in crv_dataset]
    _, preds = grouped_cv(y, groups, baseline(crv_dataset), n_folds=3, seeds=[0])
    assert np.isfinite(preds[0]).all() and ((preds[0] >= 0) & (preds[0] <= 1)).all()
