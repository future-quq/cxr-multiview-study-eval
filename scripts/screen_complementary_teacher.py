"""Train a fixed dual-encoder linear teacher on cached, patient-isolated features."""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from torch import nn
from scripts.medical_teacher import read_features
from scripts.run_eva_x_patient_check import verify_patient_partition
from src.comparison import align_probabilities, file_sha256, paired_patient_bootstrap
from src.data import load_manifest, study_table
from src.io_utils import write_json
from src.labels import CLASS_NAMES, ID_COLUMNS
from src.metrics import calculate_metrics


def select_features(features, keys, labels, table):
    index = pd.MultiIndex.from_arrays(np.asarray(keys).T)
    requested = pd.MultiIndex.from_frame(table[ID_COLUMNS])
    if index.has_duplicates or requested.has_duplicates:
        raise ValueError('Duplicate cached/requested study identifiers')
    positions = index.get_indexer(requested)
    if (positions < 0).any():
        raise ValueError('Missing cached study features')
    if not np.array_equal(labels[positions], table[CLASS_NAMES].to_numpy()):
        raise ValueError('Cached/manifest label mismatch')
    return np.asarray(features[positions], dtype=np.float32)


def standardize(train, others):
    mean = train.mean(0)
    std = train.std(0).clip(1e-4)
    return (train - mean) / std, [(x - mean) / std for x in others], mean, std


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    pair = ROOT / 'outputs/gated_contribution_audit_20261018'
    pilot = ROOT / 'outputs/validation_reliability_20261018'
    champion = ROOT.parent / 'x胸片的模型学习/交接接收_20261018/project/outputs/eva_push083_20261018/fusion_check/original_validation/predictions/probabilities.csv'
    manifests = {'train': pilot / 'train.csv',
                 'official_validation': ROOT / 'data/official_zip/val.csv',
                 'ordinary_audit': pilot / 'ordinary_audit.csv',
                 'repeat_visit_audit': pilot / 'repeat_visit_audit.csv'}
    teacher_paths = {'rad_dino': ROOT / 'outputs/official_teacher_v1',
                     'medsiglip': ROOT / 'outputs/medsiglip_teacher_v1'}
    protocol = dict(
        candidate='Standardized concatenation of frozen RAD-DINO CLS and MedSigLIP pooler study features; one new linear 10-label head',
        seed=42, epochs=100, optimizer='AdamW', lr=.001, weight_decay=.001,
        loss='Unweighted independent-label BCE', full_batch=True, device='cpu', threads=4,
        normalize='Mean/std fitted only on 17270 training studies; constant std floor1e-4',
        checkpoint_selection='Original validation AUC only; no audit model/weight selection',
        primary_teacher_blend_weight=.25, alternative_weights_tested=False,
        reference='Patient-isolated control from the completed two-epoch tail experiment',
        champion_check='78.7 fusion checked only on its original validation; never evaluated as independent on its training patients',
        screening_gate=dict(minimum_control_original_delta=.001,
                            minimum_champion_original_delta=.001,
                            minimum_ordinary_delta=-.001,
                            minimum_repeat_delta=.001, repeat_ci95_lower_above=0),
        bootstrap=dict(repetitions=1000, seed=20261024, unit='patient'),
        limitations=['Cached encoders are frozen, but upstream pretraining overlap is not ruled out',
                     'Original validation and both monitor panels have already been inspected repeatedly',
                     'AUC differences and intervals are exploratory, with no correction for adaptive selection',
                     'This probes a complementary teacher, not the best possible teacher after full fine-tuning',
                     'No direct hidden official score mapping; no >20-visit stress patients',
                     'Teacher itself is not certified for deployment; student compression must be evaluated separately'],
        online_submission=False, automatic_student_training=False)
    write_json(out / 'protocol.json', protocol)
    protected_paths = [Path(__file__), ROOT/'scripts/medical_teacher.py', ROOT/'src/comparison.py',
                       ROOT/'src/data.py', ROOT/'src/metrics.py', out/'protocol.json', champion,
                       *manifests.values()]
    for teacher in teacher_paths.values():
        protected_paths += [teacher / split / filename for split in ('train', 'val')
                            for filename in ('features.npz', 'features.json')]
    for panel in ('official_validation', 'ordinary_audit', 'repeat_visit_audit'):
        protected_paths.append(pair / f'control_{panel}/predictions/probabilities.csv')
    protected = {str(p): file_sha256(p) for p in protected_paths}
    write_json(out / 'protected_sources.json', protected)
    state = dict(status='running', pid=os.getpid(), started_local=time.strftime('%Y-%m-%d %H:%M:%S'),
                 online_submission_performed=False, student_training_started=False)

    def progress(**values):
        state.update(values)
        state['seconds'] = time.perf_counter() - started
        write_json(out/'progress.pending.json', state)
        (out/'progress.pending.json').replace(out/'progress.json')
        print(json.dumps(state, ensure_ascii=False), flush=True)

    try:
        progress(stage='verify_and_align_cached_features')
        frames = {name: load_manifest(p) for name, p in manifests.items()}
        tables = {name: study_table(frame) for name, frame in frames.items()}
        verify_patient_partition(load_manifest(ROOT/'data/official_zip/train.csv'), frames['train'],
                                 pd.concat([frames['ordinary_audit'], frames['repeat_visit_audit']]),
                                 frames['official_validation'])
        arrays = {name: [] for name in frames}
        identities = {}
        image_hashes = {}
        for name, directory in teacher_paths.items():
            identities[name] = {}
            image_hashes[name] = {}
            for split in ('train', 'val'):
                x, keys, labels, meta = read_features(directory/split/'features.npz', split)
                expected = ROOT / f'data/official_zip/{split}.csv'
                if meta['manifest_sha256'] != file_sha256(expected):
                    raise ValueError('Cached source manifest changed')
                identities[name][split] = meta['encoder']
                image_hashes[name][split] = meta['image_paths_and_bytes_sha256']
                names = ['official_validation'] if split == 'val' else ['train', 'ordinary_audit', 'repeat_visit_audit']
                for panel in names:
                    arrays[panel].append(select_features(x.numpy(), keys, labels.numpy(), tables[panel]))
            if identities[name]['train'] != identities[name]['val']:
                raise ValueError('Encoder identity differs between train/val')
        if image_hashes['rad_dino'] != image_hashes['medsiglip']:
            raise ValueError('Two cached encoders did not read identical image sets')
        arrays = {name: np.concatenate(values, axis=1) for name, values in arrays.items()}
        others = [name for name in arrays if name != 'train']
        train, standardized, mean, std = standardize(arrays['train'], [arrays[name] for name in others])
        arrays = {'train': torch.from_numpy(train), **{name: torch.from_numpy(value) for name, value in zip(others, standardized)}}
        train_y = torch.from_numpy(tables['train'][CLASS_NAMES].to_numpy(np.float32))
        val_y = tables['official_validation'][CLASS_NAMES].to_numpy(np.float32)
        head = nn.Linear(train.shape[1], 10)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.001)
        criterion = nn.BCEWithLogitsLoss()
        best_auc = -1.
        history = []
        for epoch in range(1, 101):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(arrays['train']), train_y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite teacher loss')
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                val_prob = head(arrays['official_validation']).sigmoid().numpy()
            auc = calculate_metrics(val_y, val_prob)['mean_auc']
            history.append(dict(epoch=epoch, loss=float(loss.detach()), validation_auc=auc))
            if auc > best_auc:
                best_auc, best_epoch = auc, epoch
                best_state = copy.deepcopy(head.state_dict())
            if epoch == 1 or epoch % 10 == 0:
                progress(stage='train_dual_encoder_linear_head', epoch=epoch, epochs=100,
                         validation_auc=auc, best_auc=best_auc)
        head.load_state_dict(best_state)
        write_json(out/'history.json', history)
        torch.save(dict(format='dual_frozen_teacher_head_v1', state_dict=best_state,
                        mean=torch.from_numpy(mean), std=torch.from_numpy(std),
                        encoder_identities=identities, classes=CLASS_NAMES,
                        feature_order=list(teacher_paths), selected_epoch=best_epoch,
                        train_manifest_sha256=file_sha256(manifests['train'])), out/'teacher_head.pth')
        # Head fitting and checkpoint selection are finished before audit scores are opened.
        progress(stage='fixed_blend_comparison', selected_epoch=best_epoch)
        panels = {}
        for panel in others:
            table = tables[panel]
            with torch.no_grad():
                teacher_prob = head(arrays[panel]).sigmoid().numpy()
            reference = align_probabilities(pair/f'control_{panel}/predictions/probabilities.csv', table)
            blend = .75 * reference + .25 * teacher_prob
            probabilities = pd.DataFrame(table[ID_COLUMNS])
            probabilities[CLASS_NAMES] = teacher_prob
            probabilities.to_csv(out/f'{panel}_teacher_probabilities.csv', index=False)
            blend_frame = pd.DataFrame(table[ID_COLUMNS])
            blend_frame[CLASS_NAMES] = blend
            blend_frame.to_csv(out/f'{panel}_blend_probabilities.csv', index=False)
            truth = table[CLASS_NAMES].to_numpy()
            metrics = {name: calculate_metrics(truth, p) for name, p in
                       [('reference', reference), ('teacher', teacher_prob), ('blend', blend)]}
            bootstrap = paired_patient_bootstrap(truth, reference, blend, table.Subject_id.to_numpy(),
                                                  repetitions=1000, seed=20261024)
            panels[panel] = dict(metrics=metrics, delta_auc=metrics['blend']['mean_auc']-metrics['reference']['mean_auc'],
                                 bootstrap=bootstrap)
            progress(stage='fixed_blend_comparison', completed_panel=panel,
                     delta_auc=panels[panel]['delta_auc'])
        table = tables['official_validation']
        teacher_prob = align_probabilities(out/'official_validation_teacher_probabilities.csv', table)
        champion_prob = align_probabilities(champion, table)
        truth = table[CLASS_NAMES].to_numpy()
        champion_auc = calculate_metrics(truth, champion_prob)['mean_auc']
        champion_blend_auc = calculate_metrics(truth, .75*champion_prob+.25*teacher_prob)['mean_auc']
        champion_delta = champion_blend_auc - champion_auc
        ci = panels['repeat_visit_audit']['bootstrap']['delta_percentile_interval']
        passed = bool(panels['official_validation']['delta_auc'] >= .001 and champion_delta >= .001
                      and panels['ordinary_audit']['delta_auc'] >= -.001
                      and panels['repeat_visit_audit']['delta_auc'] >= .001 and ci and ci[0] > 0)
        if any(file_sha256(p) != digest for p, digest in protected.items()):
            raise RuntimeError('Frozen teacher screening input changed')
        result = dict(panels=panels, champion_original_validation=dict(
            reference_auc=champion_auc, fixed_blend_auc=champion_blend_auc, delta_auc=champion_delta,
            scope='Original validation only; existing fusion trained on audit patients'),
            screening_gate_pass=passed, selected_epoch=best_epoch,
            teacher_feature_dim=train.shape[1], patient_partition_verified=True,
            cached_encoder_frozen=True, normalization_train_only=True,
            official_score_forecast=None, new_submission_created=False, student_training_started=False)
        write_json(out/'result.json', result)
        lines = ['# 组合教师互补性试验', '',
                 '固定25%组合教师概率＋75%患者隔离对照。教师头只用17270次训练检查拟合，原验证集选轮次。', '',
                 '| 面板 | 对照AUC | 组合教师AUC | 固定融合AUC | 增益 |', '|---|---:|---:|---:|---:|']
        for name, panel in panels.items():
            metric = panel['metrics']
            lines.append(f'|{name}|{metric["reference"]["mean_auc"]:.6f}|{metric["teacher"]["mean_auc"]:.6f}|{metric["blend"]["mean_auc"]:.6f}|{panel["delta_auc"]:+.6f}|')
        lines += ['', f'78.7版原验证AUC：{champion_auc:.6f}；加25%教师后：{champion_blend_auc:.6f}；差值{champion_delta:+.6f}。',
                  f'预定筛选通过：{passed}。复诊面板增益的患者配对95%区间：{ci}。', '',
                  '这是复用已有两种冻结编码器形成的新组合教师，不是下载了第三个模型。未蒸馏新学生、未导出提交、未在线提交。',
                  '如未通过则停止本轮，不把没有可靠融合收益的教师投入完整蒸馏。若通过，仍需验证蒸馏能否保留收益和部署时延。', '',
                  '各面板已被查看，统计区间未校正反复选模。预训练语料重叠未知，压力面板不能复制测试中超过20次检查的长尾；不能换算官方分数。']
        (out/'结果说明.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
        progress(status='complete', stage='finished', screening_gate_pass=passed,
                 completed_local=time.strftime('%Y-%m-%d %H:%M:%S'))
    except BaseException as error:
        progress(status='failed', error=f'{type(error).__name__}: {error}')
        raise


if __name__ == '__main__':
    main()
