"""Paired prompt-level analysis of completed, integrity-checked video groups."""
import argparse
import json
from pathlib import Path
import numpy as np
from run_threeway_videophy import ROOT, read, save, sha, stamp

VALIDATION = {69,73,103,126,150,173,224,341}
RETIRED_VALIDATION = {65,100}  # Previously used in energy development/calibration.
RESERVED = VALIDATION | RETIRED_VALIDATION  # Conservatively withhold both lists.


def summarize_step_costs(points):
    """Count scheduled decisions, including the full cost of rejected proposals."""
    result = []
    for condition, step in sorted({(p['condition'], p['step']) for p in points}):
        group = [p for p in points if (p['condition'], p['step']) == (condition, step)]
        n = len(group)
        accepted = sum(p['accepted'] for p in group)
        seconds = sum(p['spectral_seconds'] for p in group)
        result.append(dict(condition=condition, step=step, scheduled_decisions=n,
            accepted_decisions=accepted, rejected_decisions=n-accepted,
            acceptance_fraction=accepted/n,
            candidate_energy_evaluations=sum(p['candidate_count'] for p in group),
            total_spectral_seconds=seconds, mean_spectral_seconds_per_decision=seconds/n,
            total_callback_seconds=sum(p['callback_seconds'] for p in group)))
    return result


def paired_statistics(matrix, names, bootstrap_seed=20261126, repeats=10000):
    """Rows are prompts; resample whole rows jointly across all conditions."""
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != len(names) or not np.isfinite(matrix).all():
        raise ValueError('Require a finite prompt-by-condition matrix')
    n = len(matrix)
    if n == 0: return []
    ci = None
    if n >= 2:
        rng = np.random.default_rng(bootstrap_seed)
        means = matrix[rng.integers(0, n, size=(repeats, n))].mean(1)
        ci = np.quantile(means, [.025, .975], axis=0)
    return [dict(condition=name, n_prompts=n, mean=float(matrix[:,i].mean()),
        median=float(np.median(matrix[:,i])), positive=int((matrix[:,i]>0).sum()),
        negative=int((matrix[:,i]<0).sum()), unchanged=int((matrix[:,i]==0).sum()),
        descriptive_bootstrap95=None if ci is None else ci[:,i].tolist()) for i,name in enumerate(names)]


def collect(batch, baseline, variants, reserve_validation=True):
    protocol = read(batch / 'experiment.json')
    rows, inputs, withheld, points, log_inputs = [], {}, [], [], {}
    for scene in protocol['scenes']:
        line = scene['line_1based']; path = batch / f'line_{line:04d}' / 'summary.json'
        if not path.exists(): continue
        if reserve_validation and line in RESERVED:
            withheld.append(line); continue
        summary = read(path)
        if summary['state'] != 'complete': raise ValueError('Incomplete scene summary')
        inputs[str(path)] = sha(path)
        conditions = {r['variant']: r for r in summary['conditions']}
        if set(conditions) != {baseline, *variants}: raise ValueError('Incomplete comparison conditions')
        for variant, row in conditions.items():
            manifest = read(batch / f'line_{line:04d}' / variant / 'manifest.json')
            sample = manifest['samples'][0]
            if (manifest['status'] != 'complete' or sample['prompt'] != scene['prompt'] or sample['seed'] != 42
                    or row['sha256'] != sample['sha256'] or sha(row['video']) != row['sha256']):
                raise ValueError('Comparison/video provenance mismatch')
            if variant != baseline and sample.get('guidance_log'):
                log = batch / f'line_{line:04d}' / variant / sample['guidance_log']
                updates = [u for u in (json.loads(s) for s in log.read_text().splitlines())
                           if u['kind'] == 'update']
                if [u['step_index'] for u in updates] != [25,30,35,40,45]:
                    raise ValueError('Incomplete guidance schedule in completed comparison')
                log_inputs[str(log)] = sha(log)
                for u in updates:
                    candidates = [u['nominal'], *u['attempts']]
                    points.append(dict(line_1based=line, condition=variant,
                        step=u['step_index'], accepted=u['status']=='applied',
                        candidate_count=len(candidates),
                        spectral_seconds=sum(c['energy_seconds'] for c in candidates),
                        callback_seconds=u['seconds']))
        ref = conditions[baseline]
        for variant in variants:
            row = conditions[variant]
            rows.append(dict(line_1based=line, condition=variant,
                delta_pc=row['pc']-ref['pc'], delta_sa=row['sa']-ref['sa'],
                baseline_pc=ref['pc'], guided_pc=row['pc'], baseline_sa=ref['sa'], guided_sa=row['sa'],
                final_energy_difference=row['final_energy']-ref['final_energy'],
                accepted_updates=row.get('accepted_updates'), generation_seconds=row['generation_seconds'],
                comparison=summary['comparison']))
    lines = sorted({r['line_1based'] for r in rows})
    statistics = {}
    for metric in ['delta_pc', 'delta_sa', 'final_energy_difference']:
        matrix = [[next(r[metric] for r in rows if r['line_1based']==line and r['condition']==variant)
                   for variant in variants] for line in lines]
        statistics[metric] = paired_statistics(matrix, variants) if matrix else []
    joint = {variant: dict(
        pc_and_sa_nondecreasing=sum(r['delta_pc']>0 and r['delta_sa']>=0 for r in rows if r['condition']==variant),
        pc_up_sa_down=sum(r['delta_pc']>0 and r['delta_sa']<0 for r in rows if r['condition']==variant),
        energy_down_pc_down=sum(r['final_energy_difference']<0 and r['delta_pc']<0 for r in rows if r['condition']==variant))
        for variant in variants}
    return dict(batch=str(batch), completed_scored_scenes=len(lines), planned_scenes=len(protocol['scenes']),
        included_lines=lines, reserved_validation_summaries_withheld=withheld,
        input_summary_sha256=inputs, statistics=statistics, joint_outcomes=joint, per_prompt=rows,
        guidance_log_sha256=log_inputs, guidance_step_records=points,
        guidance_step_statistics=summarize_step_costs(points))


def main(output):
    full = collect(ROOT / 'runs/5b-threeway-videophy-20261126', 'cogvideox', ['videorepa','physical_guidance'])
    pilot = collect(ROOT / 'runs/5b-jepa-strength-gpu3-20261126', 'baseline', ['alpha_005','alpha_010','alpha_020'])
    output.parent.mkdir(parents=True,exist_ok=True)
    result = dict(recorded_at_utc=stamp(), analysis_source_sha256=sha(Path(__file__)),
        full_batch=full, strength_pilot=pilot,
        reserved_validation_lines=sorted(VALIDATION),
        retired_validation_lines=sorted(RETIRED_VALIDATION),
        withheld_from_tuning_lines=sorted(RESERVED),
        validation_protocol=str(ROOT/'runs/5b-energy-revision-audit-20261126/followup_proposal_v2.json'),
        validation_protocol_sha256=sha(ROOT/'runs/5b-energy-revision-audit-20261126/followup_proposal_v2.json'),
        scope=['Use matched prompt as the resampling unit; strengths and spectral probes are not independent samples.',
            'Bootstrap intervals are descriptive, unadjusted and conditional on observed prompts; correlated or duplicate scenes and tuning selection limit inference.',
            'Do not infer physics correctness from PC or frame-change statistics alone; review full comparisons and action preservation.',
            'Reserved follow-up validation scenes are withheld from this tuning report; raw complete batch outputs are retained unchanged.',
            'Only final exported-video energies are compared across outputs; intermediate energy drops are never summed as final improvement.'],
        chosen_strength=None, automatic_promotion=False)
    save(output,result)
    print({k:result[k]['completed_scored_scenes'] for k in ['full_batch','strength_pilot']})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'runs/5b-energy-revision-audit-20261126/paired_progress.json')
    main(parser.parse_args().output.resolve())
