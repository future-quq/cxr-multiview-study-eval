"""Apply predeclared fixed-mixture gates and export a candidate if they pass."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.io_utils import write_json
from src.distillation import sha256_file


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--report',default='original_validation_v1/report.json')
    args=parser.parse_args()
    out=ROOT/'outputs/fixed_resolution_mix_20261018'
    protocol=json.loads((out/'acceptance_protocol.json').read_text(encoding='utf-8'))
    report_path=out/args.report
    report=json.loads(report_path.read_text(encoding='utf-8'))
    score=report['validation']['mean_auc']
    if (report['studies']!=859 or report['images']!=1422
            or abs(report['reload_macro_auc_difference'])>protocol['reload_max_auc_difference']
            or report['reload_probability_max_abs_difference']>protocol['reload_max_probability_difference']):
        raise RuntimeError('Mixture original-image validation gate failed')
    passed=score>=protocol['score_baseline']+protocol['minimum_gain'] and report['latency']['local_sample_budget_pass']
    summary=dict(mean_auc=score,delta_vs_official_baseline_local_auc=score-protocol['score_baseline'],
                 weights=protocol['weights'],local_latency_pass=report['latency']['local_sample_budget_pass'],
                 latency=report['latency'],candidate_prepared=False,official_score=None,
                 official_baseline=78.7,official_T4_verified=False,online_submission_performed=False,
                 validation_report=str(report_path),runtime_options=report['runtime_options'],
                 limitation='One fixed mixture; repeated use of official validation; no independent validation of new mixture',
                 reload_probability_max_abs_difference=report['reload_probability_max_abs_difference'],
                 reload_macro_auc_difference=report['reload_macro_auc_difference'])
    write_json(out/'acceptance.json',summary)
    if passed:
        project=ROOT/'outputs/eva_resolution_20261018/project'
        command=[sys.executable,'-u','scripts/infer_resolution_mix.py','--spec',str(out/'deployment.json'),
                 '--manifest','data/official_zip/test.csv','--out',str(out/'test_inference')]
        with (out/'test_inference.log').open('a',encoding='utf-8') as stream:
            subprocess.run(command,cwd=project,env={**os.environ,'PYTHONIOENCODING':'utf-8'},
                stdout=stream,stderr=subprocess.STDOUT,check=True,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        test=json.loads((out/'test_inference/report.json').read_text(encoding='utf-8'))
        if test['studies']!=1414 or test['images']!=2218 or test['exports']['all']['rows']!=14140:
            raise RuntimeError('Test export is incomplete')
        delivery=ROOT.parent/'x胸片的模型学习/下一次候选_固定跨分辨率融合_20261018'
        delivery.mkdir(exist_ok=False)
        shutil.copy2(out/'test_inference/predictions/all_classes.csv',delivery/'submission.csv')
        summary.update(candidate_prepared=True,delivery=str(delivery),
                       csv_sha256=sha256_file(delivery/'submission.csv'),rows=14140)
        write_json(delivery/'文件核验.json',summary)
        (delivery/'先看说明.md').write_text(
            f'# 固定跨分辨率融合候选\n\n原图验证AUC {score:.6f}，比已获78.7分方案本地提高'
            f'{summary["delta_vs_official_baseline_local_auc"]:.6f}。这不是官方新成绩，不保证线上提高。'
            '\n\n权重为37.5%改进320EVA、37.5%新384EVA、25%旧KD。原图重载、本机抽样延迟及完整14140行导出通过。'
            '官方T4和新融合的独立患者复核尚未完成。未在线上传，78.7方案保留。\n',encoding='utf-8')
    write_json(out/'acceptance.json',summary)
    (out/'本轮判断.md').write_text(
        f'# 固定混合验收\n\n原图AUC {score:.6f}；相对已提交方案本地差'
        f'{summary["delta_vs_official_baseline_local_auc"]:+.6f}；本机速度通过：{summary["local_latency_pass"]}。'
        f'\n\n提交候选已准备：{summary["candidate_prepared"]}。'
        '\n\n如速度不通过，仅保留研究/教师候选，不替换现有部署方案。没有官方新分数。\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='latency'},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
