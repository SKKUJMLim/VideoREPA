"""CPU-only retrospective spectral audit; not counterfactual generation results.

Compare exact JEPA log-volume with explicitly labeled regularized surrogates.
Calibrate regularizers from six retained original spectra, without using PC.
No frozen production runner, trajectory, or energy definition is changed.
"""
import argparse
import csv
import json
from pathlib import Path
import sys
import numpy as np

from run_threeway_videophy import ROOT, read, save, sha, stamp


def log_volume(singular, regularizer=0., eps=1e-6):
    s = np.asarray(singular, dtype=np.float64)
    if s.ndim != 1 or not s.size or not np.isfinite(s).all() or (s <= 0).any():
        raise ValueError('Require a finite positive non-null singular spectrum')
    if not np.isfinite(regularizer) or regularizer < 0 or not np.isfinite(eps) or eps <= 0:
        raise ValueError('Invalid regularizer or floor')
    logs = np.log(np.maximum(s, eps))
    if regularizer == 0:
        return float(logs.sum())
    return float(.5 * np.logaddexp(2*logs, np.log(regularizer)).sum())


def choose(scores, minimum_gain):
    if minimum_gain < 0 or not np.isfinite(minimum_gain) or not all(np.isfinite(v) for v in scores.values()):
        raise ValueError('Invalid scores or threshold')
    candidates = [(v, k) for k, v in scores.items() if k != 'nominal' and v > scores['nominal'] + minimum_gain]
    return max(candidates)[1] if candidates else 'nominal'


def rank_band_change(original, candidate):
    a, b = np.sort(original), np.sort(candidate)
    if a.shape != b.shape: raise ValueError('Mismatched spectral dimensions')
    delta = np.log(b) - np.log(a)
    cut = max(1, len(delta)//5)
    total_abs = float(np.abs(delta).sum())
    return dict(score_gain=float(delta.sum()), lower20_score_gain=float(delta[:cut].sum()),
        lower20_absolute_change_share=float(np.abs(delta[:cut]).sum()/total_abs) if total_abs else 0.,
        note='Ordered singular-value bands, not corresponding singular-vector modes')


def historical_cases():
    root = ROOT / 'runs'
    frequency = read(root / '5b-clean-frequency-20261126/summary.json')
    cases = []
    for i, scene in enumerate(frequency['results'], 1):
        row = next(r for r in scene['conditions'] if r['variant'] == 'clean_5')
        cases.append(dict(name=scene['scene'], line_1based=scene['line_1based'],
            folder=root / f'5b-clean-frequency-20261126/scene_{i:02d}/clean_5',
            actual_delta_pc=row['delta_pc'], actual_delta_sa=row['delta_sa']))
    dive = read(root / '5b-dynamic-diving-20261126/summary.json')['conditions']
    cases.append(dict(name='diving', line_1based=32,
        folder=root / '5b-dynamic-diving-20261126/scene_01/physical_guidance',
        actual_delta_pc=dive[1]['pc']-dive[0]['pc'], actual_delta_sa=dive[1]['sa']-dive[0]['sa']))
    return cases


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    spectrum_dir = ROOT / 'runs/5b-jepa-spectrum-20261125'
    originals = [read(spectrum_dir / f'scene_{i:02d}_original.json') for i in range(1, 7)]
    pool = np.concatenate([np.square(r['singular_values']) for r in originals])
    lambdas = {f'reg_q{int(q*100):02d}': float(np.quantile(pool, q)) for q in [.1, .25, .5]}
    methods = dict(exact_legacy_threshold=dict(regularizer=0., threshold='relative_total_energy'),
        exact_fixed_gain=dict(regularizer=0., threshold='absolute_per_dimension'),
        **{name: dict(regularizer=value, threshold='absolute_per_dimension') for name, value in lambdas.items()})
    cases = historical_cases()
    inputs = sorted(spectrum_dir.glob('scene_*_*.json'))
    for case in cases:
        inputs += sorted((case['folder'] / 'spectral_energy').glob('energy_*.json'))
        inputs += [case['folder'] / 'manifest.json']
        manifest = read(case['folder'] / 'manifest.json')
        inputs += [case['folder'] / manifest['samples'][0]['guidance_log']]
    inputs += [ROOT / 'runs/5b-clean-frequency-20261126/summary.json', ROOT / 'runs/5b-dynamic-diving-20261126/summary.json']
    protocol = dict(created_at_utc=stamp(), source=__file__, source_sha256=sha(__file__),
        input_sha256={str(p): sha(p) for p in inputs}, methods=methods,
        hypotheses=['Small singular values may disproportionately affect accepted score changes.',
            'Regularized E_lambda=-0.5*sum(log(sigma^2+lambda)) may change candidate rankings; it is not exact JEPA-SCORE.',
            'A fixed per-dimension gain isolates acceptance from additive offsets in energy.'],
        regularizer_calibration='Quantiles of squared singular values pooled across six retained original videos only; no PC fitting',
        thresholds={'legacy_tau': .001, 'fixed_gain_per_dimension': .001},
        limitations=['Retrospective development diagnostics only.',
            'Alternate selections from stored candidates do not reproduce the subsequent counterfactual trajectory or its PC.',
            'Prior wheel/hammer and diving differ in CFG/precision; report separately.',
            'Four freeze/blur controls are quality/action diagnostics, not labeled physical violations.',
            'Same full spectrum is reused: this audit demonstrates no Jacobian runtime saving.',
            'No new method is promoted or applied to the running GPU batches by this script.'])
    save(out / 'protocol.json', protocol)
    candidate_rows, case_rows, all_spectra = [], [], []
    for case in cases:
        folder = case['folder']; manifest = read(folder / 'manifest.json')
        records = [json.loads(line) for line in (folder / manifest['samples'][0]['guidance_log']).read_text().splitlines()]
        updates = [r for r in records if r['kind'] == 'update']
        choices = {m: [] for m in methods}; selected_bands = []
        for update in updates:
            specs = {}
            for label, c in [('nominal', update['nominal'])] + [(f'sign_{r["sign"]:+d}', r) for r in update['attempts']]:
                raw = read(folder / 'spectral_energy' / f'energy_{c["energy_call"]:04d}.json')
                s = np.array(raw['singular_values']); all_spectra.append(raw)
                if len(s) != 1023 or abs(log_volume(s)-raw['score_nonnull']) > 1e-8:
                    raise RuntimeError('Cannot reproduce stored exact energy')
                specs[label] = s
            expected = 'nominal' if update['selected_sign'] is None else f'sign_{update["selected_sign"]:+d}'
            if expected != 'nominal': selected_bands.append(rank_band_change(specs['nominal'], specs[expected]))
            for name, method in methods.items():
                values = {k: log_volume(s, method['regularizer']) for k, s in specs.items()}
                threshold = (.001*max(abs(values['nominal']), 1.) if method['threshold']=='relative_total_energy' else .001*1023)
                chosen = choose(values, threshold); choices[name].append(chosen)
                if name == 'exact_legacy_threshold' and chosen != expected:
                    raise RuntimeError('Stored reference decision not reproduced')
                for label, value in values.items():
                    candidate_rows.append(dict(scene=case['name'], step=update['step_index'], method=name,
                        candidate=label, score=value, gain_per_dimension=(value-values['nominal'])/1023,
                        minimum_gain=threshold, selected=label==chosen, original_selected=label==expected))
        case_rows.append(dict(name=case['name'], line_1based=case['line_1based'],
            actual_original_method_delta_pc=case['actual_delta_pc'], actual_original_method_delta_sa=case['actual_delta_sa'],
            config=manifest['config'], choices=choices,
            changed_decisions={m: sum(a!=b for a,b in zip(v,choices['exact_legacy_threshold'])) for m,v in choices.items()},
            selected_rank_band_changes=selected_bands,
            counterfactual_pc=None))
    controls = []
    for scene in [1, 6]:
        original = originals[scene-1]['singular_values']
        for variant in ['freeze_first', 'blur_sigma3']:
            modified = read(spectrum_dir / f'scene_{scene:02d}_{variant}.json')['singular_values']
            controls.append(dict(scene=scene, variant=variant, rank_band_change=rank_band_change(original,modified),
                score_gain={m: log_volume(modified,v['regularizer'])-log_volume(original,v['regularizer']) for m,v in methods.items()}))
    summary = dict(state='complete', cases=case_rows, controls=controls, methods=methods,
        spectrum_count=len(all_spectra), minimum_nonnull_singular=min(r['singular_min'] for r in all_spectra),
        total_clipped_nonnull=sum(r['clipped_nonnull_count'] for r in all_spectra),
        maximum_assembled_vjp_relative_error=max(r['assembled_vjp_relative_error'] for r in all_spectra),
        conclusion_scope='Numerical/candidate-ranking audit only. No new generated-video PC results.')
    save(out / 'summary.json', summary)
    with (out / 'candidate_scores.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(candidate_rows[0]));writer.writeheader();writer.writerows(candidate_rows)
    print(json.dumps({k: summary[k] for k in ['state','spectrum_count','minimum_nonnull_singular','total_clipped_nonnull']}))
    for c in case_rows: print(json.dumps(dict(scene=c['name'],changed_decisions=c['changed_decisions'],actual_delta_pc=c['actual_original_method_delta_pc'])))
    print(json.dumps({'control_score_gains': controls}, ensure_ascii=False))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();main(args.output.resolve())
