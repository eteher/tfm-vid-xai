"""Pruebas de la inferencia estadística y de la agregación por unidad física."""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score

from src.config import PATHS
from src.evaluation.statistics import (
    aggregate_by_specimen,
    aggregate_scores_by_specimen,
    auroc,
    bootstrap_mean_interval,
    clopper_pearson,
    cluster_bootstrap_auroc,
    cluster_bootstrap_metrics,
    confusion_by_group,
    fpr_at_tpr,
    holm_bonferroni,
    mcnemar_exact,
    metrics_from_confusions,
    paired_wilcoxon,
    specimen_rate,
)
from tests.notebook_loader import notebook_definitions

SEED = 5


@pytest.fixture(scope="module")
def field_manifest() -> pd.DataFrame:
    return pd.read_csv(PATHS.field_data_dir / "manifiesto.csv")


def test_clopper_pearson_matches_beta_quantiles() -> None:
    low, high = clopper_pearson(3, 11)
    assert low == pytest.approx(stats.beta.ppf(0.025, 3, 9))
    assert high == pytest.approx(stats.beta.ppf(0.975, 4, 8))
    assert clopper_pearson(0, 21)[0] == 0.0
    assert clopper_pearson(21, 21)[1] == 1.0
    assert all(np.isnan(clopper_pearson(0, 0)))


def test_physical_units_in_real_field_manifest(field_manifest: pd.DataFrame) -> None:
    assert len(field_manifest) == 69
    leaves = field_manifest[field_manifest["clase"] == "ood_foliar"]
    organs = field_manifest[field_manifest["clase"] == "ood_no_foliar"]
    assert leaves["id_muestra"].nunique() == 11 and len(leaves) == 15
    assert organs["id_muestra"].nunique() == 21 and len(organs) == 30
    rate = specimen_rate(organs["id_muestra"].tolist(), np.ones(len(organs), dtype=bool))
    assert (rate.images, rate.specimens, rate.specimen_events) == (30, 21, 21)
    assert rate.rate == 1.0 and rate.high == 1.0 and rate.low < 1.0


def test_aggregation_rules() -> None:
    ids = ["a", "a", "b", "b", "b", "c"]
    flags = np.array([True, False, False, False, False, True])
    assert aggregate_by_specimen(ids, flags, "any")[1].tolist() == [True, False, True]
    assert aggregate_by_specimen(ids, flags, "all")[1].tolist() == [False, False, True]
    _, maxima = aggregate_scores_by_specimen(ids, np.array([1.0, 3.0, 2.0, 2.0, 5.0, 4.0]), "max")
    assert maxima.tolist() == [3.0, 5.0, 4.0]
    with pytest.raises(ValueError):
        aggregate_by_specimen(ids, flags[:-1])


def test_specimen_rate_counts_images_and_specimens() -> None:
    rate = specimen_rate(["a", "a", "b"], np.array([True, True, False]))
    assert (rate.images, rate.image_events, rate.specimens, rate.specimen_events) == (3, 2, 2, 1)
    assert rate.rate == pytest.approx(0.5)


def test_auroc_and_fpr_match_scikit_learn() -> None:
    rng = np.random.default_rng(SEED)
    positives, negatives = rng.normal(1.0, 1.0, 300), rng.normal(0.0, 1.0, 200)
    expected = roc_auc_score(
        np.r_[np.ones(300), np.zeros(200)], np.r_[positives, negatives]
    )
    assert auroc(positives, negatives) == pytest.approx(expected)
    threshold = np.quantile(positives, 0.05, method="lower")
    assert fpr_at_tpr(positives, negatives, 0.95) == pytest.approx((negatives >= threshold).mean())


def test_cluster_bootstrap_interval_contains_point_estimate() -> None:
    rng = np.random.default_rng(SEED)
    positives, negatives = rng.normal(1.0, 1.0, 120), rng.normal(0.0, 1.0, 90)
    interval = cluster_bootstrap_auroc(
        positives, np.arange(120) // 3, negatives, np.arange(90) // 3, n_resamples=400, seed=SEED
    )
    assert interval.low <= interval.point <= interval.high
    assert interval.point == pytest.approx(auroc(positives, negatives))


def test_cluster_bootstrap_metrics_matches_macro_f1() -> None:
    rng = np.random.default_rng(SEED)
    labels = rng.integers(0, 4, 400)
    predictions = np.where(rng.random(400) < 0.8, labels, rng.integers(0, 4, 400))
    groups = np.arange(400) // 4
    ids, confusions = confusion_by_group(labels, predictions, groups, 4)
    assert len(ids) == 100
    point = metrics_from_confusions(confusions.sum(axis=0).reshape(1, 4, 4))
    assert float(point["macro_f1"][0]) == pytest.approx(
        f1_score(labels, predictions, average="macro")
    )
    intervals = cluster_bootstrap_metrics(
        labels, [predictions], groups, 4, n_resamples=300, seed=SEED
    )
    interval = intervals["macro_f1"]
    assert interval.low <= interval.point <= interval.high
    assert interval.point == pytest.approx(float(point["macro_f1"][0]))


def test_mcnemar_exact_matches_binomial_test() -> None:
    first = np.array([True] * 30 + [False] * 5 + [True] * 10)
    second = np.array([False] * 30 + [True] * 5 + [True] * 10)
    result = mcnemar_exact(first, second)
    assert (result.only_a, result.only_b) == (30, 5)
    assert result.p_value == pytest.approx(stats.binomtest(5, 35, 0.5).pvalue)
    assert mcnemar_exact(first, first).p_value == 1.0


def test_holm_bonferroni_is_monotone_and_capped() -> None:
    adjusted = holm_bonferroni([0.01, 0.04, 0.03, 0.5])
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert all(0.0 <= value <= 1.0 for value in holm_bonferroni([0.9, 0.8]))


def test_wilcoxon_and_paired_bootstrap() -> None:
    first = np.array([0.9, 0.8, 0.85, 0.95, 0.7, 0.75])
    second = first - np.array([0.05, 0.02, 0.04, 0.03, 0.06, 0.01])
    assert paired_wilcoxon(first, second) == pytest.approx(stats.wilcoxon(first, second).pvalue)
    assert paired_wilcoxon(first, first) == 1.0
    interval = bootstrap_mean_interval(first - second, n_resamples=500, seed=SEED)
    assert 0.0 < interval.low <= interval.point <= interval.high


@pytest.mark.parametrize(
    "name", ["clopper_pearson", "aggregate_by_specimen", "mcnemar_exact", "holm_bonferroni"]
)
def test_notebook_embeds_statistics_module_verbatim(name: str) -> None:
    from pathlib import Path

    source = ast.parse(Path("src/evaluation/statistics.py").read_text(encoding="utf-8"))
    original = next(
        node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == name
    )
    embedded = notebook_definitions()[name]
    assert ast.dump(original) == ast.dump(embedded)
