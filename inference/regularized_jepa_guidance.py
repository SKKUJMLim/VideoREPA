"""Separate regularized spectral experiment; frozen production code is reused.

The generator is single-threaded at callback boundaries. A scoped selector
override reuses the audited clean-estimate callback, restores its globals on
every exit, and never changes source files or another worker process.
"""
import math
from pathlib import Path
import time
from unittest.mock import patch

import clean_jepa_guidance
from clean_jepa_guidance import CleanJEPAGuidance
from jepa_spectral_guidance import FullPooledSpectrum
from scripts.audit_spectral_regularization import log_volume
from scripts.run_threeway_videophy import save

DIMENSION = 1023


def select_mean_log_descent(energy, candidates, minimum_mean_log_gain):
    if not math.isfinite(minimum_mean_log_gain) or minimum_mean_log_gain < 0:
        raise ValueError('Invalid absolute mean-log-gain threshold')
    if not math.isfinite(energy) or any(not math.isfinite(c['energy']) for c in candidates):
        raise FloatingPointError('Nonfinite spectral energy')
    threshold = DIMENSION * minimum_mean_log_gain
    eligible = [c for c in candidates if energy - c['energy'] > threshold]
    return min(eligible, key=lambda c: c['energy']) if eligible else None


def regularized_record(raw, regularizer):
    if raw['effective_dimension'] != DIMENSION or len(raw['singular_values']) != DIMENSION:
        raise ValueError('This experiment requires the complete 1023-dimensional non-null spectrum')
    exact = log_volume(raw['singular_values'])
    if abs(exact - raw['score_nonnull']) > 1e-8:
        raise ValueError('Stored exact score does not match its singular values')
    score = log_volume(raw['singular_values'], regularizer)
    result = dict(raw, exact_energy_density=raw['energy_density'], exact_score_nonnull=raw['score_nonnull'],
        energy_density=-score, score_nonnull=score, spectral_regularizer=regularizer,
        energy_kind='exact_nonnull_log_volume' if regularizer == 0 else 'regularized_nonnull_log_volume_surrogate',
        score_definition='0.5 * sum(log(sigma_i^2 + lambda)); 1023 non-null singular values; lambda0 is exact JEPA score',
        score_units='Jacobian with respect to ImageNet-standardized RGB, 16 frames at256x256')
    for key in ['floor_sensitivity', 'score_with_structural_zero_floor']:
        if key in result: result['exact_'+key] = result.pop(key)
    return result


class FullRegularizedSpectrum:
    def __init__(self, encoder, folder, regularizer):
        if not math.isfinite(regularizer) or regularizer < 0:
            raise ValueError('Regularizer must be finite and nonnegative')
        self.folder = Path(folder); self.folder.mkdir(exist_ok=True)
        self.regularizer = regularizer
        self.exact = FullPooledSpectrum(encoder, self.folder.parent / 'exact_spectral_energy')

    def __call__(self, video, metadata):
        started = time.perf_counter()
        raw = self.exact(video, metadata)
        result = regularized_record(raw, self.regularizer)
        result['exact_record'] = str(self.exact.folder / f'energy_{raw["call"]:04d}.json')
        result['seconds'] = time.perf_counter() - started
        save(self.folder / f'energy_{raw["call"]:04d}.json', result)
        return result


class RegularizedCleanJEPAGuidance(CleanJEPAGuidance):
    def __init__(self, pipe, encoder, config, output_dir, generation_config):
        # Explicit keys prevent a legacy configuration silently becoming a new method.
        regularizer = float(config['spectral_regularizer'])
        minimum = float(config['minimum_mean_log_gain'])
        if not math.isfinite(regularizer) or regularizer < 0 or not math.isfinite(minimum) or minimum < 0:
            raise ValueError('Invalid regularized guidance configuration')
        super().__init__(pipe, encoder, config, output_dir, generation_config)
        self.regularizer, self.minimum = regularizer, minimum
        self.scorer = FullRegularizedSpectrum(encoder, Path(output_dir) / 'spectral_energy', regularizer)

    def __call__(self, pipeline, step, timestep, callback_kwargs):
        with patch.object(clean_jepa_guidance, 'select_descent', select_mean_log_descent):
            return super().__call__(pipeline, step, timestep, callback_kwargs)

    def _record(self, record):
        record = dict(record, spectral_regularizer=self.regularizer,
            minimum_mean_log_gain=self.minimum,
            energy_kind='exact_nonnull_log_volume' if self.regularizer == 0 else 'regularized_nonnull_log_volume_surrogate',
            acceptance_rule='(E_nominal - E_candidate) / 1023 > minimum_mean_log_gain; additive-offset invariant')
        if record['kind'] == 'update':
            record['selected_mean_log_gain'] = (record['energy_before'] - record['energy_after']) / DIMENSION
        super()._record(record)
