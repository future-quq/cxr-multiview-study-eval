"""Local official teacher run with verified feature shards and resumable progress."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.medical_teacher import MODELS, extract, fit, load_encoder, read_features
from src.data import load_manifest, resolve_image_root, study_table
from src.distillation import sha256_file
from src.io_utils import configure_runtime, write_json
from src.labels import ID_COLUMNS


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    write_json(temporary, value)
    temporary.replace(path)


def extract_split(manifest, split, destination, loaded, chunk_size, progress, model='rad-dino'):
    """Completed shards are immutable; incomplete staging files can be retried."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    frame = load_manifest(manifest)
    table = study_table(frame)
    source = Path(resolve_image_root(manifest))
    if not source.is_file() or source.suffix.lower() != ".zip":
        raise ValueError("This resumable runner expects the audited immutable ZIP source")
    identity = dict(manifest_sha256=sha256_file(manifest), split=split, chunk_size=chunk_size,
                    source=str(source), source_bytes=source.stat().st_size,
                    source_mtime_ns=source.stat().st_mtime_ns, encoder=loaded[2])
    state_path = destination / "identity.json"
    if state_path.exists():
        if json.loads(state_path.read_text(encoding="utf-8")) != identity:
            raise ValueError("Resume rejected: manifest, source ZIP, encoder or chunk size changed")
    else:
        atomic_json(state_path, identity)
    blocks = []
    done_images = 0
    began = time.perf_counter()
    for number, start in enumerate(range(0, len(table), chunk_size)):
        keys = table.iloc[start:start + chunk_size][ID_COLUMNS]
        subset = keys.merge(frame, on=ID_COLUMNS, how="left", sort=False)
        block = destination / f"block_{number:05d}.npz"
        if block.exists():
            features, actual_keys, labels, metadata = read_features(block, split)
            if (metadata['encoder'] != loaded[2] or metadata['manifest_sha256'] != sha256_file(block.with_suffix('.csv'))
                    or actual_keys.tolist() != keys.to_numpy().tolist()):
                raise ValueError(f"Invalid completed shard {block}")
        else:
            # extract() writes to staging. Publish the metadata last, then the
            # next launch can distinguish a complete block from interrupted IO.
            csv = block.with_suffix('.csv')
            subset.to_csv(csv, index=False)
            staging = destination / f"pending_{number:05d}.npz"
            if staging.exists() or staging.with_suffix('.json').exists():
                # Preserve interrupted artifacts as evidence, without consuming
                # them as complete features or overwriting them silently.
                stamp = str(time.time_ns())
                for path in (staging, staging.with_suffix('.json')):
                    if path.exists():
                        path.rename(path.with_name(path.name + '.interrupted_' + stamp))
            args = SimpleNamespace(manifest=str(csv), img_root=str(source), out=str(staging),
                                   split=split, device='cuda', model=model)
            metadata = extract(args, loaded_encoder=loaded)
            staging.with_suffix('.json').replace(block.with_suffix('.json'))
            staging.replace(block)
            features, actual_keys, labels, metadata = read_features(block, split)
        blocks.append(block)
        done_images += metadata['images']
        progress(split=split, studies_done=min(start + chunk_size, len(table)), studies_total=len(table),
                 images_done=done_images, images_total=len(frame), completed_blocks=len(blocks),
                 elapsed_this_launch_seconds=time.perf_counter()-began)
    # Block digests retain actual image-byte provenance without rereading 55 GB
    # to reconstruct a streaming hashlib state after a resumed run.
    features, keys, labels, fingerprints = [], [], [], []
    for block in blocks:
        x, k, y, metadata = read_features(block, split)
        features.append(x.numpy()); keys.append(k); labels.append(y.numpy())
        fingerprints.append(metadata['image_paths_and_bytes_sha256'])
    output = destination / 'features.npz'
    temporary = destination / 'features.pending.npz'
    np.savez_compressed(temporary, features=np.concatenate(features), keys=np.concatenate(keys), labels=np.concatenate(labels))
    temporary.replace(output)
    metadata.update(manifest_sha256=identity['manifest_sha256'], features_sha256=sha256_file(output),
                    studies=len(table), images=len(frame),
                    image_paths_and_bytes_sha256=hashlib.sha256(''.join(fingerprints).encode('ascii')).hexdigest(),
                    image_fingerprint_semantics='SHA256 of concatenated hex per-block path-and-image-byte digests',
                    block_size_studies=chunk_size, blocks=len(blocks),
                    seconds=time.perf_counter()-began, seconds_scope='this launch including shard reuse and merge')
    atomic_json(output.with_suffix('.json'), metadata)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--local-model', required=True)
    parser.add_argument('--model', choices=MODELS, default='rad-dino')
    parser.add_argument('--data', default='data/official_zip')
    parser.add_argument('--chunk-size', type=int, default=128)
    args = parser.parse_args(argv)
    if args.chunk_size < 1:
        parser.error('chunk-size must be positive')
    configure_runtime()
    out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    # Exclusive file prevents duplicate runners competing for one GPU/output.
    lock = out / 'running.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    status = dict(status='running', pid=os.getpid(), started_local=time.strftime('%Y-%m-%d %H:%M:%S'),
                  scope='official train/val frozen teacher; head fit; no test or student long training')
    def progress(**values):
        status.update(values)
        atomic_json(out/'progress.json', status)
        print(json.dumps(status, ensure_ascii=False), flush=True)
    try:
        progress(stage='loading_encoder')
        teacher = SimpleNamespace(model=args.model, local_model=args.local_model, hf_auth=False, device='cuda')
        loaded = load_encoder(teacher)
        paths = {}
        for split in ('train', 'val'):
            progress(stage='extracting', split=split)
            paths[split] = extract_split(Path(args.data)/f'{split}.csv', split, out/split,
                                         loaded, args.chunk_size, progress, model=args.model)
        progress(stage='training_head')
        report = fit(SimpleNamespace(train_features=str(paths['train']), val_features=str(paths['val']),
                                     out=str(out/'head'), epochs=100, lr=.001, seed=42))
        progress(status='complete', stage='finished', teacher_macro_auc=report['teacher_macro_auc'],
                 finished_local=time.strftime('%Y-%m-%d %H:%M:%S'))
    except BaseException as error:
        progress(status='failed', error=f'{type(error).__name__}: {error}', traceback=traceback.format_exc())
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
