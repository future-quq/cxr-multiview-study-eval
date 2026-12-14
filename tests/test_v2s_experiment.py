import json
import pytest


def test_v2s_budget_rejects_skipped_updates_and_incomplete_coverage(tmp_path):
    from scripts.run_v2s_experiment import validated_history
    path = tmp_path / 'history.json'
    valid = dict(optimizer_updates=1158, train_studies=18513, train_images=30344)
    path.write_text(json.dumps([valid]))
    assert len(validated_history(tmp_path)) == 1
    for field in valid:
        bad = {**valid, field: valid[field]-1}
        path.write_text(json.dumps([bad]))
        with pytest.raises(ValueError):
            validated_history(tmp_path)


def test_v2s_prerequisites_reject_mismatched_initialization_and_unequal_student_budget():
    from scripts.run_v2s_experiment import validate_recipes
    common = dict(arch='efficientnet_v2_s', pooling='mean', img_size=320, batch_size=2,
                  accum_steps=8, epochs=6, seed=42, expected_initial_state='a'*64,
                  deterministic_training=True, pretrained=True)
    recipes = {'control': dict(common, distill_alpha=0., distill_cache='', out='a'),
               'kd': dict(common, distill_alpha=.3, distill_cache='google.csv', out='b')}
    validate_recipes(recipes)
    for key, changed in [('expected_initial_state', 'b'*64), ('batch_size', 1), ('epochs', 7)]:
        invalid = {arm: dict(value) for arm, value in recipes.items()}
        invalid['kd'][key] = changed
        with pytest.raises(ValueError):
            validate_recipes(invalid)
