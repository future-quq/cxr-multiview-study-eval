"""Compare our ASL to one pinned upstream file; no data or weights are used.

Download the linked losses.py yourself, then pass --reference-file. The Git blob
hash must match before loading it. The upstream source is not bundled here.
"""
import argparse
import hashlib
import sys
from pathlib import Path
from types import ModuleType

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.losses import AsymmetricLoss
from src.io_utils import env_info, write_json

REFERENCE_URL = ("https://raw.githubusercontent.com/Alibaba-MIIL/ASL/"
                 "8c9e0bd8d5d450cf19093363fc08aa7244ad4408/src/loss_functions/losses.py")
REFERENCE_BLOB_SHA = "72117224267978bd136908432e3a244d74baecaf"


def main(argv=None):
    parser = argparse.ArgumentParser("ASL 官方源码归一化数值/梯度对照（CPU）")
    parser.add_argument("--reference-file", required=True)
    parser.add_argument("--out", default="outputs/asl_reference_check.json")
    args = parser.parse_args(argv)
    source = Path(args.reference_file).read_bytes()
    actual = hashlib.sha1(b"blob " + str(len(source)).encode() + b"\0" + source).hexdigest()
    if actual != REFERENCE_BLOB_SHA:
        raise ValueError("参考源码与已核验的固定版本不一致；请原样下载，保留换行")
    module = ModuleType("pinned_upstream_asl")
    exec(compile(source, args.reference_file, "exec"), module.__dict__)
    generator = torch.Generator().manual_seed(732)
    inputs = torch.rand(8, 10, generator=generator) * 10 - 5
    target = (torch.rand(8, 10, generator=generator) > 0.7).float()
    comparisons = []
    for gamma_pos in (0, 1):
        for detach in (False, True):
            ours_x = inputs.clone().requires_grad_()
            ref_x = inputs.clone().requires_grad_()
            ours = AsymmetricLoss(gamma_pos=gamma_pos, detach_focal_weight=detach)(ours_x, target)
            reference = module.AsymmetricLoss(
                gamma_neg=4, gamma_pos=gamma_pos, clip=0.05,
                disable_torch_grad_focal_loss=detach)(ref_x, target) / target.numel()
            ours.backward()
            reference.backward()
            value_difference = abs(ours.item() - reference.item())
            gradient_difference = (ours_x.grad - ref_x.grad).abs().max().item()
            passed = value_difference <= 1e-6 and gradient_difference <= 1e-6
            comparisons.append(dict(gamma_neg=4, gamma_pos=gamma_pos, clip=0.05,
                                    detach_focal_weight=detach, loss_difference=value_difference,
                                    maximum_gradient_difference=gradient_difference, passed=passed))
    result = dict(environment=env_info(), reference_url=REFERENCE_URL,
                  reference_git_blob_sha=actual, upstream_reduction="sum / (N*C)",
                  comparisons=comparisons, passed=all(row["passed"] for row in comparisons),
                  scope="fixed binary targets and moderate logits [-5,5] on CPU; no clinical data, convergence or GPU claims",
                  difference_note="Our positive log term uses stable logsigmoid; upstream clamps log(sigmoid). Extreme logits need separate stability checks.")
    write_json(args.out, result)
    if not result["passed"]:
        raise AssertionError("ASL reference comparison failed; see report")
    print("4 ASL value/gradient comparisons passed. Report:", args.out)
    return result


if __name__ == "__main__":
    main()
