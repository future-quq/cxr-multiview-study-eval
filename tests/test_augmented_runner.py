import json

import pytest

from scripts.run_augmented_kd_experiment import validate_recipe, validated_history


def test_formal_recipe_rejects_changes_even_without_stop_key():
    recipe = dict(student_augmentation='mild', epochs=6, arch='efficientnet_b0', pooling='mean',
        batch_size=4, accum_steps=4, distill_alpha=.3, distill_temperature=2, deterministic_training=True,
        strict_updates=True, amp_dtype='bfloat16', img_size=320, resize_mode='letterbox', seed=42,
        pretrained=True, num_workers=2, lr=8e-5, head_lr_mult=5.)
    validate_recipe(recipe)
    for key, value in [('student_augmentation', 'none'), ('epochs', 12), ('batch_size', 8),
                        ('distill_alpha', 0), ('stop_after_epoch', 1)]:
        with pytest.raises(ValueError, match='recipe'):
            validate_recipe({**recipe, key: value})


def test_formal_history_rejects_skipped_updates_and_missing_images(tmp_path):
    path = tmp_path/'history.json'
    row = dict(epoch=1, optimizer_updates=1158, train_studies=18513, train_images=30344)
    path.write_text(json.dumps([row]))
    assert len(validated_history(tmp_path)) == 1
    for key, value in [('epoch', 2), ('optimizer_updates', 1157), ('train_images', 30000)]:
        path.write_text(json.dumps([{**row, key: value}]))
        with pytest.raises(ValueError, match='budget'):
            validated_history(tmp_path)
