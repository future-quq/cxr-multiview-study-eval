import numpy as np
import pandas as pd
import pytest

from scripts.screen_complementary_teacher import select_features, standardize
from src.labels import CLASS_NAMES, ID_COLUMNS


def fixture_data():
    keys = np.array([['p1', 's1'], ['p2', 's2'], ['p3', 's3']])
    labels = np.zeros((3, 10), dtype=np.float32)
    labels[1, 0] = 1
    table = pd.DataFrame(keys[[1, 0]], columns=ID_COLUMNS)
    table[CLASS_NAMES] = labels[[1, 0]]
    return np.arange(6).reshape(3, 2), keys, labels, table


def test_cached_features_follow_requested_studies_and_labels():
    features, keys, labels, table = fixture_data()
    np.testing.assert_array_equal(select_features(features, keys, labels, table), features[[1, 0]])


def test_cached_features_reject_wrong_labels_and_missing_studies():
    features, keys, labels, table = fixture_data()
    wrong = labels.copy()
    wrong[1, 0] = 0
    with pytest.raises(ValueError, match='label'):
        select_features(features, keys, wrong, table)
    table.loc[0, 'Study_id'] = 'absent'
    with pytest.raises(ValueError, match='Missing'):
        select_features(features, keys, labels, table)


def test_cached_features_reject_duplicate_identifiers():
    features, keys, labels, table = fixture_data()
    keys[2] = keys[0]
    with pytest.raises(ValueError, match='Duplicate'):
        select_features(features, keys, labels, table)


def test_standardization_never_fits_validation_values():
    train = np.array([[1., 3.], [3., 3.]], dtype=np.float32)
    validation = np.array([[1000., 3.]], dtype=np.float32)
    normalized, others, mean, std = standardize(train, [validation])
    np.testing.assert_array_equal(mean, [2., 3.])
    np.testing.assert_allclose(std, [1., 1e-4])
    np.testing.assert_array_equal(normalized[:, 0], [-1., 1.])
    np.testing.assert_array_equal(others[0][:, 0], [998.])
