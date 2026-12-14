import pandas as pd
import pytest
from scripts.run_eva_x_patient_check import verify_patient_partition


def frames():
    original = pd.DataFrame(dict(Subject_id=['a', 'a', 'b'], Study_id=['s1', 's2', 's3'],
                                 image=['1.png', '2.png', '3.png'], label=[0., 1., 1.]))
    selection = pd.DataFrame(dict(Subject_id=['c'], Study_id=['s4'], image=['4.png'], label=[0.]))
    return original, original.iloc[:2].copy(), original.iloc[2:].copy(), selection


def test_partition_is_patient_disjoint_and_exact():
    verify_patient_partition(*frames())


def test_same_patient_different_study_leakage_is_rejected():
    original, train, holdout, selection = frames()
    with pytest.raises(ValueError, match='Patient overlap'):
        verify_patient_partition(original, train.iloc[:1], pd.concat([train.iloc[1:], holdout]), selection)


def test_changed_labels_in_partition_are_rejected():
    original, train, holdout, selection = frames()
    holdout.loc[holdout.index[0], 'label'] = 0.
    with pytest.raises(ValueError, match='Partition changed'):
        verify_patient_partition(original, train, holdout, selection)


def test_selection_patient_overlap_is_rejected():
    original, train, holdout, selection = frames()
    selection['Subject_id'] = 'b'
    with pytest.raises(ValueError, match='Patient overlap'):
        verify_patient_partition(original, train, holdout, selection)
