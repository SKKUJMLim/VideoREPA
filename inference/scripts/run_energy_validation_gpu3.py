"""Held-out paired execution after a frozen development-only method selection.

Never inspect validation videos/scores during preparation. Generate one matched
baseline and one selected energy method per reserved prompt, all on GPU3.
Selection is explicit; completion of this driver does not promote the method.
"""
import argparse
import fcntl
from pathlib import Path
import shutil
from unittest.mock import patch

import run_energy_followup_gpu3 as dev
from run_threeway_videophy import (ROOT, PYTHON, read, save, sha, stamp,
    verify_protocol, archive_partial, probe_video)
from run_jepa_strength_gpu3 import launch, SCENES, STRENGTHS
from analyze_jepa_comparisons import VALIDATION, paired_statistics

ELIGIBLE = ('exact_relative', 'exact_fixed', 'regularized', 'projected64')
LINES = sorted(VALIDATION)


def selected_variants(protocol):
    method = protocol.get('selected_method')
    if protocol.get('phase') != 'independent_validation' or method not in ELIGIBLE:
        raise ValueError('Expected a frozen independent-validation energy method')
    variants = ['baseline', method]
    if protocol.get('variants') != variants:
        raise ValueError('Validation must contain exactly baseline and selected method')
    if [s['line_1based'] for s in protocol['scenes']] != LINES:
        raise ValueError('Wrong reserved validation prompts')
    return variants


def admission(development, selection):
    with (development / '.batch.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Development driver is still live') from exc
    status = read(development / 'status.json')
    if (status.get('state'), status.get('completed_videos'), status.get('completed_scenes')) != ('complete', 56, 8):
        raise RuntimeError('Complete all56 development conditions/eight scenes before validation')
    protocol = read(development / 'experiment.json')
    if protocol['phase'] != 'development' or [s['line_1based'] for s in protocol['scenes']] != list(SCENES):
        raise ValueError('Wrong development protocol')
    dev.check_protocol(development, protocol)
    choice = read(selection)
    if (choice.get('phase') != 'independent_validation' or choice.get('method') not in ELIGIBLE
            or choice.get('strength') != protocol['strength'] or choice.get('validation_lines') != LINES):
        raise ValueError('Freeze one development energy method/strength and the reserved eight lines')
    if (choice.get('validation_outputs_seen_before_freeze') is not False
            or not choice.get('rationale') or choice.get('reviewed_development_lines') != list(SCENES)):
        raise ValueError('Record development review and validation-exposure attestation')
    if choice.get('development_protocol_sha256') != sha(development / 'experiment.json'):
        raise ValueError('Selection identifies a different development protocol')
    evidence = [selection, development / 'experiment.json', development / 'status.json']
    for line in SCENES:
        folder = development / f'line_{line:04d}'
        summary = folder / 'summary.json'
        visual = folder / 'method_comparison_visual_review.json'
        if read(summary)['state'] != 'complete':
            raise RuntimeError('Incomplete development comparison')
        if (choice.get('development_summary_sha256', {}).get(str(line)) != sha(summary)
                or choice.get('development_visual_review_sha256', {}).get(str(line)) != sha(visual)):
            raise ValueError('Missing/stale reviewed development comparison')
        evidence.extend([summary, visual])
    return protocol, choice, evidence


def chosen_physics(development, protocol, method):
    if method not in ELIGIBLE:
        raise ValueError('Only a declared energy method can enter primary validation')
    if method == 'exact_relative':
        name = next(k for k, v in STRENGTHS.items() if v == protocol['strength'])
        path = Path(protocol['pilot']) / (name + '.json')
    else:
        path = development / (method + '.json')
    config = read(path)
    if config['strength'] != protocol['strength'] or config['guidance_steps'] != dev.STEPS:
        raise ValueError('Selected physics configuration differs from development')
    return config, path


def prepare(out, development, selection):
    original, choice, evidence = admission(development, selection)
    method = choice['method']
    physics, physics_source = chosen_physics(development, original, method)
    # This metadata contains prompt text only. No reserved output directory is read.
    full = ROOT / 'runs/5b-threeway-videophy-20261126/experiment.json'
    full_protocol = read(full)
    scenes = [next(s for s in full_protocol['scenes'] if s['line_1based'] == line) for line in LINES]
    if any(s['tokens'] > 226 for s in scenes):
        raise ValueError('Validation prompt would be truncated')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'prompts.txt').write_text('\n'.join(s['prompt'] for s in scenes) + '\n')
    base = dict(original['matched_generation'], prompts_file=str(out / 'prompts.txt'),
        prompt_protocol='Fixed reserved validation prompts; one seed42; selected method frozen first')
    save(out / 'baseline_config.json', base)
    save(out / (method + '.json'), physics)
    files = set(original['source_hashes']) | {
        'inference/scripts/run_energy_validation_gpu3.py',
        'inference/scripts/score_energy_validation_gpu3.py',
        'inference/scripts/analyze_jepa_comparisons.py'}
    dependencies = evidence + [full, physics_source]
    dependencies += [development / name for name in original['config_hashes']]
    protocol = dict(created_at_utc=stamp(), phase='independent_validation', physical_gpu=3,
        selected_method=method, variants=['baseline', method], scenes=scenes,
        strength=original['strength'], development=str(development), selection=str(selection),
        matched_generation=base, reused_conditions=[], analysis_protocol=original['analysis_protocol'],
        source_hashes={f: sha(ROOT / f) for f in sorted(files)},
        source_files=dict(original['source_files'], **{str(out / 'prompts.txt'): sha(out / 'prompts.txt')}),
        config_hashes={f: sha(out / f) for f in ['baseline_config.json', method + '.json']},
        dependencies={str(p): sha(p) for p in dependencies},
        exposure_attestation=choice['validation_outputs_seen_before_freeze'],
        validation_policy='Freeze method/config before any reserved output inspection; no per-scene tuning or PC candidate selection.',
        fresh_matched_conditions=16,
        limitations=['Exposure attestation records reviewer knowledge; software cannot prove no prior human exposure.',
            'One seed and eight reserved prompts; no automatic success declaration.',
            'These prompts cease to be unseen after inspection; subsequent revisions need a newly reserved set.',
            'Independent PC/SA and full exact final energy; manual action/visual review required.'])
    selected_variants(protocol)
    save(out / 'experiment.json', protocol)
    for f in files:
        dest = out / 'source_snapshot' / f
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / f, dest)
    save(out / 'status.json', dict(state='prepared', physical_gpu=3, completed_videos=0, completed_scenes=0))


def check_protocol(out, protocol):
    selected_variants(protocol)
    verify_protocol(out, protocol)
    for path, digest in protocol['dependencies'].items():
        if sha(path) != digest:
            raise RuntimeError('Frozen validation dependency changed: ' + path)
    admission(Path(protocol['development']), Path(protocol['selection']))


def validate_condition(folder, scene, variant, protocol):
    result = dev.validate_condition(folder, scene, variant, protocol)
    if result and variant != 'baseline':
        if result[0]['physics']['config'] != read(folder.parent.parent / (variant + '.json')):
            raise ValueError('Validation physics differs from frozen selected configuration')
    return result


def command(out, folder, scene, variant):
    protocol = read(out / 'experiment.json')
    if variant not in selected_variants(protocol):
        raise ValueError('Unselected validation condition')
    method = protocol['selected_method']
    if variant == 'baseline':
        script, mode = ROOT / 'inference/cogvideox_baseline.py', 'baseline'
    else:
        script = ROOT / 'inference/scripts' / (
            'run_clean_jepa_video.py' if method == 'exact_relative' else dev.METHODS[method][0])
        mode = 'jepa-spectral'
    return [str(PYTHON), '-u', str(script), '--config', str(out / 'baseline_config.json'),
        '--physics-config', str(out / (method + '.json')), '--prompt', scene['prompt'],
        '--method', mode, '--device', 'cuda:0', '--world-device', 'cuda:0',
        '--gpu-memory-fraction', '.75', '--seeds', '42', '--offload', 'model', '--output-dir', str(folder)]


def summarize_validation(out, protocol):
    rows, hashes = [], {}
    for scene in protocol['scenes']:
        path = out / f'line_{scene["line_1based"]:04d}' / 'summary.json'
        summary = read(path)
        if summary['state'] != 'complete':
            raise RuntimeError('Validation comparison incomplete')
        hashes[str(path)] = sha(path)
        row = next(r for r in summary['conditions'] if r['variant'] == protocol['selected_method'])
        rows.append(dict(line_1based=scene['line_1based'], **row))
    statistics = {m: paired_statistics([[r[m]] for r in rows], [protocol['selected_method']])
                  for m in ['delta_pc', 'delta_sa', 'delta_pc_fp32', 'delta_sa_fp32']}
    save(out / 'validation_summary.json', dict(created_at_utc=stamp(), phase='independent_validation',
        selected_method=protocol['selected_method'], completed_scenes=len(rows), per_prompt=rows,
        statistics=statistics, input_summary_sha256=hashes, promotion=False,
        visual_review='required; statistics alone do not establish physical/action-preserving improvement',
        limitations=protocol['limitations']))


def run(out):
    protocol = read(out / 'experiment.json')
    variants = selected_variants(protocol)
    status = dict(state='starting', physical_gpu=3, completed_videos=0, completed_scenes=0)
    with (out / '.batch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            check_protocol(out, protocol)
            for scene in protocol['scenes']:
                check_protocol(out, protocol)
                folder = out / f'line_{scene["line_1based"]:04d}'
                folder.mkdir(exist_ok=True)
                status.update(active_line=scene['line_1based'])
                for variant in variants:
                    dest = folder / variant
                    status.update(phase='generation', active_variant=variant)
                    if validate_condition(dest, scene, variant, protocol) is None:
                        archive_partial(dest)
                        launch(out, status, command(out, dest, scene, variant), folder / (variant + '.log'))
                    _, _, video = validate_condition(dest, scene, variant, protocol)
                    probe_video(video)
                    dev.validate_trace(dest, variant)
                    status['completed_videos'] += 1
                    save(out / 'status.json', status)
                if not (folder / 'terminal_energy/summary.json').exists():
                    status.update(phase='terminal_exact_energy', active_variant='both')
                    launch(out, status, [str(PYTHON), '-u', str(ROOT / 'inference/scripts/score_energy_validation_gpu3.py'),
                        '--scene-dir', str(folder), '--physics-config', str(out / (protocol['selected_method'] + '.json'))],
                        folder / 'terminal_energy.log')
                # Only input enumeration changes in this process; frozen scorer arithmetic is reused.
                with patch.object(dev, 'VARIANTS', variants):
                    evaluation = dev.evaluation_inputs(folder, scene, protocol)
                    if not (evaluation / 'videocon/status.json').exists() or read(evaluation / 'videocon/status.json')['state'] != 'complete':
                        archive_partial(evaluation / 'videocon')
                        status.update(phase='pc_sa_evaluation', active_variant='both')
                        launch(out, status, [str(ROOT / 'T2V_videocon/bin/python'), '-u',
                            str(ROOT / 'inference/scripts/evaluate_videocon_pc_gpu3.py'), '--batch', str(evaluation)],
                            folder / 'videocon.log', own_lock=False, minimum_free_mib=19*1024)
                    dev.summarize(folder, scene, protocol)
                status['completed_scenes'] += 1
                save(out / 'status.json', status)
            summarize_validation(out, protocol)
            status.update(state='complete', promotion=False, visual_review_required=True)
        except BaseException as exc:
            status.update(state='failed', error=repr(exc))
            raise
        finally:
            save(out / 'status.json', dict(status, updated_at_utc=stamp()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--development', type=Path)
    parser.add_argument('--selection', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        if args.development is None or args.selection is None:
            parser.error('prepare requires completed --development and explicit --selection')
        prepare(args.output.resolve(), args.development.resolve(), args.selection.resolve())
    else:
        run(args.output.resolve())
