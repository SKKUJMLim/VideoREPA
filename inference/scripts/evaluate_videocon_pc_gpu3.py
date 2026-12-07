"""Score generated videos with the pinned original VideoCon-Physics on GPU3 (separate strength-pilot entrypoint).

Uses the repository's original model, processor, dataset and collator. The main
score retains the official Yes/(Yes+No) arithmetic; a stable FP32 equivalent is
recorded for numerical auditing. No thresholding before correlation analysis.
"""
import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "evaluation/videophy/videocon/training/pipeline_video"
sys.path.insert(0, str(SOURCE))
from transformers import LlamaTokenizer
from mplug_owl_video.modeling_mplug_owl import MplugOwlForConditionalGeneration
from mplug_owl_video.processing_mplug_owl import MplugOwlImageProcessor, MplugOwlProcessor, get_index
from data_utils.xgpt3_dataset import MultiModalDataset
from utils import batchify


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def yes_score(logits, ids, pad_id, yes_id, no_id):
    """Same last non-padding position and arithmetic as original get_entail."""
    padding = (ids[0] == pad_id).nonzero()
    position = int(padding[0, 0])-1 if len(padding) else ids.shape[1]-1
    if position < 0:
        raise ValueError('No non-padding prompt')
    scores = logits[0, position]
    probabilities = scores.softmax(-1)
    official = probabilities[yes_id] / (probabilities[yes_id]+probabilities[no_id])
    stable = scores[[yes_id, no_id]].float().softmax(-1)[0]
    if not torch.isfinite(official) or not torch.isfinite(stable):
        raise FloatingPointError('Nonfinite VideoCon probability')
    return dict(score=float(official), score_fp32=float(stable), answer_position=position,
                yes_logit=float(scores[yes_id]), no_logit=float(scores[no_id]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'ckpt/videocon-physics')
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '3':
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES=3')
    batch = args.batch.resolve()
    experiment = json.loads((batch/'experiment.json').read_text())
    metadata = (args.checkpoint/'.cache/huggingface/download/pytorch_model.bin.metadata').read_text().splitlines()
    if metadata[0] != experiment['analysis_protocol']['pc_revision']:
        raise ValueError('Evaluation checkpoint revision does not match the pinned protocol')
    # Import the exact official prompt templates, not generator descriptions for PC.
    import runpy
    prompts = runpy.run_path(str(ROOT/'evaluation/videophy/utils/constants.py'))
    records, inputs = [], []
    for i, scene in enumerate(experiment['scenes'], 1):
        folder = batch/f'scene_{i:02d}'/'baseline'
        manifest = json.loads((folder/'manifest.json').read_text())
        assert manifest['status'] == 'complete' and len(manifest['samples']) == 1
        sample = manifest['samples'][0]
        video = folder/sample['file']
        assert sha(video) == sample['sha256'] and sample['prompt'] == scene['prompt']
        for metric in ('pc', 'sa'):
            question = prompts['PROMPT_PHYSICS'] if metric == 'pc' else prompts['PROMPT_VTA'].format(caption=scene['caption'])
            records.append(dict(scene=i, metric=metric, video=str(video), video_sha256=sample['sha256']))
            inputs.append(dict(videopath=str(video), caption=question))
    output = batch/'videocon'
    output.mkdir(exist_ok=False)
    with (output/'inputs.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['videopath', 'caption'])
        writer.writeheader(); writer.writerows(inputs)
    status = dict(state='waiting_for_gpu3', completed=0, total=len(records))
    save(output/'status.json', status)
    with open(ROOT.parent/'.gpu3-research.lock', 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.perf_counter()
        try:
            torch.set_num_threads(4)
            torch.cuda.set_device(0)
            torch.cuda.set_per_process_memory_fraction(.90)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            random.seed(42); np.random.seed(42); torch.manual_seed(42)
            if torch.cuda.mem_get_info()[0] < 19*1024**3:
                raise RuntimeError('Need at least 19 GiB free on GPU3')
            tokenizer = LlamaTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
            image_processor = MplugOwlImageProcessor.from_pretrained(args.checkpoint, local_files_only=True)
            processor = MplugOwlProcessor(image_processor, tokenizer)
            dataset = MultiModalDataset(str(output/'inputs.csv'), tokenizer, processor, max_length=256, loss_objective='sequential')
            yes_ids = tokenizer.encode('Yes', add_special_tokens=False)
            no_ids = tokenizer.encode('No', add_special_tokens=False)
            assert len(yes_ids) == len(no_ids) == 1
            status.update(state='loading_model')
            save(output/'status.json', status)
            model, loading = MplugOwlForConditionalGeneration.from_pretrained(args.checkpoint,
                torch_dtype=torch.bfloat16, local_files_only=True, output_loading_info=True)
            if loading['missing_keys'] or loading['mismatched_keys'] or loading['error_msgs']:
                raise RuntimeError(f'Incomplete evaluation weights: {loading}')
            model.eval().requires_grad_(False).to('cuda:0')
            checkpoint_sha = sha(args.checkpoint/'pytorch_model.bin')
            if len(metadata[1]) == 64 and metadata[1] != checkpoint_sha:
                raise ValueError('Evaluation checkpoint SHA256 differs from download metadata')
            provenance = dict(model='videophysics/videocon_physics',
                revision=experiment['analysis_protocol']['pc_revision'],
                checkpoint_sha256=checkpoint_sha, experiment_sha256=sha(batch/'experiment.json'),
                model_loading=loading, physical_gpu=3, dtype='bfloat16', batch_size=1,
                versions={p:importlib.metadata.version(p) for p in ['torch','transformers','decord','sentencepiece']},
                source_hashes={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),
                    SOURCE/'mplug_owl_video/modeling_mplug_owl.py', SOURCE/'mplug_owl_video/processing_mplug_owl.py',
                    SOURCE/'mplug_owl_video/configuration_mplug_owl.py', SOURCE/'data_utils/xgpt3_dataset.py',
                    SOURCE/'utils.py',ROOT/'evaluation/videophy/utils/constants.py']},
                input_frames=32, frame_indices=get_index(49,32).tolist(),
                pc_caption_conditioning=False, sa_caption='Original short VideoPhy caption for the selected detailed prompt',
                score_definition='P(Yes)/(P(Yes)+P(No)) at final prompt token; official arithmetic, no threshold')
            save(output/'provenance.json', provenance)
            results = []
            with torch.inference_mode():
                for index, record in enumerate(records):
                    random.seed(42); np.random.seed(42); torch.manual_seed(42)
                    item = dataset[index]
                    assert item['text']['seq_length'] < 256, 'Prompt truncated'
                    pixel_sha = hashlib.sha256(item['video'].numpy().tobytes()).hexdigest()
                    data = batchify([item])
                    for key, value in data.items():
                        if torch.is_tensor(value):
                            data[key] = (value.bfloat16() if value.dtype == torch.float32 else value).to('cuda:0')
                    t0 = time.perf_counter()
                    result = model(**{k:data[k] for k in ['pixel_values','video_pixel_values','input_ids',
                        'num_images','num_videos','non_padding_mask','non_media_mask','prompt_mask']}, labels=None)
                    scored = yes_score(result['logits'], data['input_ids'], tokenizer.pad_token_id, yes_ids[0], no_ids[0])
                    row = dict(**record, **scored, processed_video_sha256=pixel_sha,
                               seconds=time.perf_counter()-t0)
                    results.append(row)
                    save(output/'scores.json', results)
                    status.update(state='running', completed=len(results), active_scene=record['scene'])
                    save(output/'status.json', status)
                    print(json.dumps(row), flush=True)
                    del result, data, item
            for i in range(0,len(results),2):
                assert results[i]['processed_video_sha256'] == results[i+1]['processed_video_sha256']
            status.update(state='complete', seconds=time.perf_counter()-started,
                          peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3)
        except BaseException as exc:
            status.update(state='failed', error=repr(exc))
            raise
        finally:
            save(output/'status.json', status)


if __name__ == '__main__':
    main()
