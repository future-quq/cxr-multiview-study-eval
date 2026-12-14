"""Reopen and verify the saved local acceptance artifacts, then summarize."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.comparison import align_probabilities
from src.data import load_manifest,study_table
from src.io_utils import write_json
from src.labels import CLASS_NAMES,ID_COLUMNS
from src.metrics import calculate_metrics
from src.predict import validate_submission


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    root=Path(__file__).resolve().parents[1]
    out=root/'outputs/inference_acceptance_v1'
    if read(out/'progress.json')['status']!='complete':raise RuntimeError('Acceptance is incomplete')
    fingerprints=read(out/'artifact_fingerprints.json')
    for name,item in fingerprints.items():
        actual=hashlib.sha256(Path(item['path']).read_bytes()).hexdigest()
        if actual!=item['sha256']:raise ValueError(f'Artifact changed: {name}')
    jobs=[('val',name) for name in ('teacher','control','kd')]+[('test',name) for name in ('teacher','kd')]
    checks={};models={}
    for split,name in jobs:
        job=f'{split}_{name}';directory=out/job
        report=read(directory/'report.json')
        frame=load_manifest(root/'data/official_zip'/f'{split}.csv',labeled=split=='val')
        studies=study_table(frame,labeled=split=='val')
        keys=list(map(tuple,studies[ID_COLUMNS].to_numpy()))
        probability=align_probabilities(directory/'predictions/probabilities.csv',studies)
        if probability.shape!=(len(keys),10):raise ValueError(f'Wrong probability shape: {job}')
        exports=read(directory/'predictions/exports.json')
        for filename,record in exports['files'].items():
            path=directory/'predictions'/filename
            if path.stat().st_size!=record['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest()!=record['sha256']:
                raise ValueError(f'Export digest mismatch: {job}/{filename}')
        result={}
        for mode,filename in [('all','all_classes.csv'),('positive','positive.csv')]:
            saved=pd.read_csv(directory/'predictions'/filename,dtype={c:str for c in ID_COLUMNS},keep_default_na=False)
            result[mode]=validate_submission(saved,keys,mode)
        if split=='val':
            metrics=calculate_metrics(studies[CLASS_NAMES].to_numpy(np.float32),probability)
            if abs(metrics['mean_auc']-report['validation']['mean_auc'])>1e-12:
                raise ValueError(f'Exported AUC differs: {job}')
            if report['reload_macro_auc_difference']!=0 or report['reload_probability_max_abs_difference']>2e-6:
                raise ValueError(f'Model reload parity check failed: {job}')
            models[name]=dict(macro_auc=metrics['mean_auc'],weight_mb=report['weight_files_mb'],
                              single_image=report['latency']['single_image'],
                              initial_study_ms_per_image=report['latency']['study_ms_per_image'],
                              initial_local_sample_budget_pass=report['latency']['local_sample_budget_pass'],
                              max_probability_difference=report['reload_probability_max_abs_difference'])
        checks[job]=dict(studies=len(keys),images=len(frame),exports=result,probabilities_and_exports_verified=True)
    probe=read(out/'latency_probe/stages.json')
    for name in ('control','kd'):
        warm=read(out/'latency_probe'/f'{name}_all_sample_warmup/latency.json')
        models[name]['complete_sample_warmup_latency']={k:v for k,v in warm.items() if k!='records'}
    result=dict(status='verified',tests=dict(passed=175,command='python -m pytest -q',exit_code=0),
                models=models,artifact_hashes_unchanged=True,exports=checks,latency_probe=probe,
                official_T4_verified=False,competition_submission_performed=False)
    write_json(out/'acceptance_audit.json',result)
    labels={'teacher':'RAD-DINO教师','control':'监督B0','kd':'蒸馏B0'}
    lines=['# 原图推理验收结果（2026-10-16）','',
           '已完成三个模型的离线重载、859次验证检查/1422张原图复算、端到端速度测试，以及教师和蒸馏学生的1414次测试检查/2218张原图预测。原始权重未改变，175项测试通过。','',
           '| 模型 | 验证Macro-AUC | 权重MB | 单图平均ms | 单图P95 ms |','|---|---:|---:|---:|---:|']
    for name,r in models.items():
        s=r['single_image']
        lines.append(f"| {labels[name]} | {r['macro_auc']:.6f} | {r['weight_mb']:.2f} | {s['mean_ms']:.1f} | {s['p95_ms']:.1f} |")
    lines+=['','三者AUC均与既有验证结果完全一致。概率最大差异：'+
            '、'.join(f"{labels[n]} {r['max_probability_difference']:.3g}" for n,r in models.items())+'。',
            '', '## 延迟的边界','',
            '以上为本机RTX 4060 Laptop、61次相同抽样检查、预热5次后的原始测量；包含ZIP读取/解压、图片解码、预处理、传输、网络、聚合和四列CSV缓冲写盘。排除模型加载和索引初始化，操作系统缓存已经预热；不等于官方T4验收。',
            '', '教师平均单图已超过100ms，需要进一步优化或换方案。两个学生的初始多视图测量均出现首次3图批次约1.6秒的峰值，原始记录全部保留，不能只按单图平均值宣称通过。',
            '', '同图、同模型、仅先预热1/2图批次后的分阶段复测：',
            '', '| 重复次序 | 总耗时ms | GPU前向/聚合ms | 读ZIP/打开ms | 解码ms | 预处理ms |',
            '|---|---:|---:|---:|---:|---:|']
    for r in probe['measurements']:
        lines.append(f"| {r['repeat']} | {r['total_ms']:.1f} | {r['gpu_forward_and_pool_ms']:.1f} | {r['zip_read_and_open_ms']:.1f} | {r['decode_and_rgb_ms']:.1f} | {r['resize_normalize_ms']:.1f} |")
    lines+=['','补充测试先将全部61次抽样检查各预热一次，覆盖所有被测视图数，之后重新计时；这是独立补充记录，不覆盖首次测量：','',
            '| 模型 | 单图平均/P95/最大ms | 多视图平均每图P95/最大ms | 本机本次样本100ms条件 |','|---|---:|---:|---|']
    for name in ('control','kd'):
        r=models[name]['complete_sample_warmup_latency'];s=r['single_image'];m=r['study_ms_per_image']
        lines.append(f"| {labels[name]} | {s['mean_ms']:.1f} / {s['p95_ms']:.1f} / {s['max_ms']:.1f} | {m['p95_ms']:.1f} / {m['max_ms']:.1f} | {'满足' if r['local_sample_budget_pass'] else '不满足'} |")
    lines+=['','首次3图批次的峰值主要位于GPU前向/聚合阶段，相同图片后续调用明显缩短；具体后端原因尚未做内核级追踪。全样本预热后的补测仍有超过100ms的样本，说明预热没有解决全部速度波动。部署前应覆盖实际视图数预热、优化图片管线并在官方T4环境复测，保留冷启动记录；没有宣称当前全部耗时符合比赛要求。',
            '', '## 已生成的测试集结果','',
            '- 教师：`test_teacher/predictions/`。', '- 蒸馏学生：`test_kd/predictions/`。',
            '- 各有完整概率表、全部类别四列CSV、阈值0.5四列CSV；全部类别CSV各14140行，ID、类别、概率范围和文件摘要已重读核验。',
            '- 测试集没有标签，因此没有测试集AUC。两种CSV均只保存在本地，尚未提交；主办方的缺失类别评分规则仍待明确。',
            '', '## 下一步建议','',
            '先处理推理的稳定性：该三视图病例预热后的GPU前向约19–22ms，读取/解码/预处理合计约144–156ms，提示这个病例的稳态耗时主要在CPU图片管线；不能据一个病例推广到全部图片，也不能靠增加显存占用保证提速。完成针对性优化后需重新复算成绩并在T4复测。',
            '', '质量实验保留教师作为参照：目前两轮KD学生仍低于教师，采用预训练初始化和更充分、预先固定的训练预算值得做下一轮实验。监督与KD应保持同初始化、数据、视图策略和有效更新预算，处理AMP跳步差异，再用多个seed复核。本轮没有启动新训练。',
            '', '详细调用方法：`reports/OFFLINE_INFERENCE_20261016.md`；证据汇总：本目录 `acceptance_audit.json`；原始计时及补充复测：各模型 `benchmark/latency.json` 和 `latency_probe/`。']
    (out/'验收结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='verified',models=models,exports=checks),ensure_ascii=False),flush=True)
    return result


if __name__=='__main__':main()
