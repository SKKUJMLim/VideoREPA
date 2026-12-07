"""Fixed projected pooled log-volume: a separate energy, not full JEPA-SCORE.

Only the feature map changes: phi(x)=W.T @ pooled_encoder(x). The saved W
is shared by all candidates/videos; no PC-dependent projection selection.
"""
import hashlib
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
import clean_jepa_guidance
from clean_jepa_guidance import CleanJEPAGuidance
from jepa_spectral_guidance import tensor_sha
from scripts.audit_projected_logvolume import projected_energy
from scripts.run_threeway_videophy import save


def load_basis(path, expected_sha256, rank, normal):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('Projection artifact hash mismatch')
    array = np.load(path, allow_pickle=False)
    if array.dtype != np.float32 or array.ndim != 2 or not 1 <= rank <= array.shape[1]:
        raise ValueError('Expected FP32 projection matrix and valid prefix rank')
    w = torch.from_numpy(array[:, :rank].copy())
    n = normal.detach().double().flatten().cpu()
    if len(n) != len(w) or rank >= len(n) or not torch.isfinite(n).all() or n.norm() <= 0:
        raise ValueError('Invalid encoder null direction')
    if not torch.isfinite(w).all() or not torch.allclose(w.double().T @ w.double(),
            torch.eye(rank, dtype=torch.float64), atol=1e-6, rtol=1e-6):
        raise ValueError('Projection columns must be orthonormal')
    if float((w.double().T @ (n/n.norm())).norm()) > 1e-6:
        raise ValueError('Projection does not exclude the encoder LayerNorm null')
    return w


def projected_jacobian(encoder, x, basis):
    """Return only k input-Jacobian rows, and independently check their adjoint."""
    y = encoder(x).mean((1, 2)).flatten()
    w = basis.to(device=x.device, dtype=torch.float32)
    if y.dtype != torch.float32 or len(y) != len(w):
        raise ValueError('Expected FP32 encoder output matching the fixed basis')
    phi = w.T @ y
    jac = np.empty((len(phi), x.numel()), dtype=np.float32)
    for k in range(len(phi)):
        grad, = torch.autograd.grad(phi[k], x, retain_graph=True)
        jac[k] = grad.detach().flatten().cpu().numpy()
    rng = torch.Generator(device=x.device).manual_seed(9001)
    v = torch.randn(phi.shape, device=x.device, generator=rng)
    direct, = torch.autograd.grad((v*phi).sum(), x)
    assembled = v.detach().double().cpu().numpy() @ jac
    target = direct.detach().flatten().double().cpu().numpy()
    denom = np.linalg.norm(target)
    error = float(np.linalg.norm(assembled-target)/denom) if denom > 0 else float('inf')
    if not math.isfinite(error) or error > 1e-3:
        raise FloatingPointError(f'Inaccurate projected Jacobian: {error}')
    return jac, error


def select_projected_descent(energy, candidates, minimum, rank):
    if not isinstance(rank, int) or rank <= 0 or not math.isfinite(minimum) or minimum < 0:
        raise ValueError('Invalid projected acceptance threshold')
    if not math.isfinite(energy) or any(not math.isfinite(c['energy']) for c in candidates):
        raise FloatingPointError('Nonfinite projected energy')
    eligible = [c for c in candidates if energy-c['energy'] > rank*minimum]
    return min(eligible, key=lambda c: c['energy']) if eligible else None


class ProjectedPooledSpectrum:
    def __init__(self, encoder, folder, basis_path, basis_sha256, rank):
        if any(p.requires_grad or p.grad is not None for p in encoder.parameters()):
            raise ValueError('Encoder must be frozen')
        normal = encoder.encoder.norm.weight.detach().double().reciprocal()
        self.basis = load_basis(basis_path, basis_sha256, rank, normal)
        self.encoder, self.rank = encoder, rank
        self.basis_path, self.basis_sha256 = str(Path(basis_path).resolve()), basis_sha256
        self.folder = Path(folder); self.folder.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def __call__(self, video, metadata):
        started = time.perf_counter(); enc = self.encoder
        checkpoint = enc.encoder.use_activation_checkpointing
        enc.encoder.use_activation_checkpointing = False
        try:
            with torch.inference_mode(False), torch.enable_grad(), torch.backends.cudnn.flags(
                    enabled=True, benchmark=False, deterministic=False, allow_tf32=False):
                x = video.detach().clone().float().contiguous().requires_grad_(True)
                if tuple(x.shape) != (1, 3, 16, 256, 256):
                    raise ValueError('Expected identical full-frame normalized V-JEPA2 input')
                jac, error = projected_jacobian(enc, x, self.basis)
                jac_seconds = time.perf_counter()-started
                del x
            if video.is_cuda: torch.cuda.empty_cache()
            with torch.no_grad():
                gram = torch.zeros(self.rank, self.rank, device=video.device, dtype=torch.float64)
                for col in range(0, jac.shape[1], 65536):
                    block = torch.from_numpy(jac[:, col:col+65536].copy()).to(video.device, dtype=torch.float64)
                    gram.addmm_(block, block.T)
                    del block
                # W already removes the known LN null. Do not remove another mode.
                result = projected_energy(gram, torch.eye(self.rank, device=video.device, dtype=torch.float64))
                del gram, jac
            result.update(metadata)
            result.update(call=self.calls, energy_density=result['energy'], score_nonnull=-result['energy'],
                effective_dimension=self.rank, energy_kind='fixed_projected_pooled_log_volume',
                full_score_estimate=False, projection_path=self.basis_path, projection_sha256=self.basis_sha256,
                seconds=time.perf_counter()-started, jacobian_seconds=jac_seconds,
                assembled_vjp_relative_error=error, input_sha256=tensor_sha(video),
                score_definition='sum(log(sigma(D_x[W.T pooled_encoder(x)]))); singular floor1e-6',
                peak_process_gpu_gib=torch.cuda.max_memory_allocated(video.device)/1024**3 if video.is_cuda else 0.)
            if any(p.requires_grad or p.grad is not None for p in enc.parameters()):
                raise RuntimeError('Encoder was not kept frozen')
            save(self.folder/f'energy_{self.calls:04d}.json', result)
            self.calls += 1
            return result
        finally:
            enc.encoder.use_activation_checkpointing = checkpoint


class ProjectedCleanJEPAGuidance(CleanJEPAGuidance):
    def __init__(self, pipe, encoder, config, output_dir, generation_config):
        rank = config['projection_rank']; minimum = float(config['minimum_mean_log_gain'])
        if not isinstance(rank, int) or not 1 <= rank < 1024 or not math.isfinite(minimum) or minimum < 0:
            raise ValueError('Invalid projected guidance configuration')
        super().__init__(pipe, encoder, config, output_dir, generation_config)
        self.rank, self.minimum = rank, minimum
        self.scorer = ProjectedPooledSpectrum(encoder, Path(output_dir)/'spectral_energy',
            config['projection_path'], config['projection_sha256'], rank)

    def __call__(self, pipeline, step, timestep, callback_kwargs):
        def selector(energy, candidates, minimum):
            return select_projected_descent(energy, candidates, minimum, self.rank)
        with patch.object(clean_jepa_guidance, 'select_descent', selector):
            return super().__call__(pipeline, step, timestep, callback_kwargs)

    def _record(self, record):
        record = dict(record, energy_kind='fixed_projected_pooled_log_volume', full_score_estimate=False,
            projection_rank=self.rank, projection_sha256=self.scorer.basis_sha256,
            minimum_mean_log_gain=self.minimum,
            acceptance_rule='(E_nominal-E_candidate)/projection_rank > minimum_mean_log_gain')
        if record['kind'] == 'update':
            record['selected_mean_log_gain'] = (record['energy_before']-record['energy_after'])/self.rank
        super()._record(record)
