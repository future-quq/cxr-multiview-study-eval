"""Compare ordered, deterministic data loading without changing a running model."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from torch.utils.data import DataLoader,Subset
from src.data import load_manifest,resolve_image_root,StudyDataset,collate_studies
from src.io_utils import configure_runtime,write_json
from src.transforms import build_transforms


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    configure_runtime()
    manifest='data/official_zip/train.csv'
    dataset=StudyDataset(load_manifest(manifest),resolve_image_root(manifest),build_transforms(320))
    indices=np.random.default_rng(712).permutation(len(dataset))[:256].tolist()
    subset=Subset(dataset,indices)
    results=[]
    for workers in [0,2,4]:
        began=time.perf_counter(); first=None; images=0; studies=0
        loader=DataLoader(subset,batch_size=4,num_workers=workers,shuffle=False,collate_fn=collate_studies)
        for image,groups,labels,keys in loader:
            if first is None:first=time.perf_counter()-began
            images+=len(image);studies+=len(keys)
        elapsed=time.perf_counter()-began
        result=dict(workers=workers,studies=studies,images=images,seconds=elapsed,
                    first_batch_seconds=first,studies_per_second=studies/elapsed,
                    steady_studies_per_second=(studies-4)/(elapsed-first))
        results.append(result);print(json.dumps(result),flush=True)
        write_json(args.out,dict(results=results,scope='CPU loading only, same ordered 256 studies; includes spawn/shutdown; existing training continues so CPU contention possible'))


if __name__=='__main__':
    main()
