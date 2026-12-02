"""Running the permutations on several cores gives the result of running them on one."""

import numpy as np
import pytest

pytest.importorskip("joblib")


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


def test_cluster_1samp_and_responsive_channels_do_not_depend_on_n_jobs():
    pytest.importorskip("mne")
    from seegma.stats import permutation_cluster_1samp, responsive_channels

    data = np.random.default_rng(0).normal(size=(12, 3, 20))
    data[:, 1, 5:12] += 1.0
    same(permutation_cluster_1samp(data, None, n_perms=40, seed=1),
         permutation_cluster_1samp(data, None, n_perms=40, seed=1, n_jobs=2))
    mask1, _ = responsive_channels(data, n_perms=40, select="fwe", seed=1)
    mask2, _ = responsive_channels(data, n_perms=40, select="fwe", seed=1, n_jobs=2)
    np.testing.assert_array_equal(mask1, mask2)


def test_cluster_glm_does_not_depend_on_n_jobs():
    pytest.importorskip("mne")
    from seegma.stats import permutation_cluster_glm

    rng = np.random.default_rng(0)
    n = 30
    hit = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    X = np.column_stack([np.ones(n), hit])
    Y = rng.normal(size=(n, 3, 15))
    Y[hit == 1, 1, 4:9] += 1.0
    same(permutation_cluster_glm(X, Y, 1, None, n_perms=40, seed=2),
         permutation_cluster_glm(X, Y, 1, None, n_perms=40, seed=2, n_jobs=2))


def test_permutation_cluster_nulls_does_not_depend_on_n_jobs():
    pytest.importorskip("mne")
    from seegma.stats import permutation_cluster_nulls

    rng = np.random.default_rng(0)
    observed = rng.normal(0.5, 0.1, size=(5, 12))
    null = rng.normal(0.5, 0.1, size=(5, 100, 12))
    same(permutation_cluster_nulls(observed, null, n_draws=40, seed=3),
         permutation_cluster_nulls(observed, null, n_draws=40, seed=3, n_jobs=2))


def test_decoding_nulls_do_not_depend_on_n_jobs():
    pytest.importorskip("sklearn")
    from seegma.decoding import (decode, generalisation_matrix_null, time_resolved_auc_null)

    rng = np.random.default_rng(0)
    y = np.repeat([0, 1], 20)
    X = rng.normal(size=(40, 4))
    X[y == 1, :2] += 1.0
    a, b = decode(X, y, n_perms=8, seed=4), decode(X, y, n_perms=8, seed=4, n_jobs=2)
    np.testing.assert_array_equal(a["null"], b["null"])
    assert a["p_perm"] == b["p_perm"]

    epochs, times = rng.normal(size=(40, 3, 5)), np.arange(5) / 10
    np.testing.assert_array_equal(time_resolved_auc_null(epochs, times, y, n_perms=4, seed=5),
                                  time_resolved_auc_null(epochs, times, y, n_perms=4, seed=5, n_jobs=2))
    np.testing.assert_array_equal(generalisation_matrix_null(epochs, times, y, n_perms=3, seed=6),
                                  generalisation_matrix_null(epochs, times, y, n_perms=3, seed=6, n_jobs=2))
