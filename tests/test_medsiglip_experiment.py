import pytest


def test_google_teacher_gate_requires_improvement_or_fixed_blend_complementarity():
    from scripts.run_medsiglip_experiment import teacher_gate
    assert teacher_gate(.796, .810, .800)['continue_student']
    assert teacher_gate(.796, .780, .803)['continue_student']
    assert not teacher_gate(.796, .780, .794)['continue_student']
    assert not teacher_gate(.796, .797, .798)['continue_student']
    with pytest.raises(ValueError):
        teacher_gate(.796, float('nan'), .800)


def test_real_profile_manifest_uses_only_training_images_without_rewriting_source(tmp_path):
    import pandas as pd
    from scripts.run_medsiglip_experiment import profile_images
    path = tmp_path / 'train.csv'
    pd.DataFrame({'image': [f'train/{i}.jpg' for i in range(200)]}).to_csv(path, index=False)
    original = path.read_bytes()
    selected = profile_images(path)
    assert len(selected) == len(set(selected)) == 128
    assert selected == profile_images(path)
    assert all(n.startswith('train/') for n in selected)
    assert path.read_bytes() == original
