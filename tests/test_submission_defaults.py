import numpy as np
import pytest

from src.predict import make_submission, validate_submission, parse_args


def test_default_export_keeps_low_probabilities_for_every_study_and_class():
    keys = [('01', '0001'), ('02', '0002')]
    probabilities = np.full((2, 10), .1)
    probabilities[0, 9] = .8
    frame = make_submission(keys, probabilities)
    assert len(frame) == 20
    assert frame.groupby(['Subject_id', 'Study_id']).size().tolist() == [10, 10]
    assert np.array_equal(frame.Probability.to_numpy().reshape(2, 10), probabilities)
    with pytest.raises(ValueError, match='全部'):
        validate_submission(frame.iloc[:-1], keys)


def test_predict_cli_defaults_to_full_probability_submission():
    assert parse_args(['--ckpt', 'best.pth']).submission_mode == 'all'
