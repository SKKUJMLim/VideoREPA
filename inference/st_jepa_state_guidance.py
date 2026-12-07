"""Exploratory post-DPM state correction using the clean-energy gradient.

This transfers a clean-space direction to the next noisy state. It is NOT
the paper's full gradient through the denoiser, and is not claimed to be the
gradient of an energy evaluated at that next state. DPM history is the native
prediction computed before the explicit state intervention.
"""
import fcntl
import json
from pathlib import Path
import time
import torch
from st_jepa_guidance import STGuidance, clean_prediction
from st_jepa_score import rms
from jepa_spectral_guidance import tensor_sha


def spatial_lowpass(gradient, cutoff=.125):
    """Orthogonal spatial Fourier projector; preserve all temporal modes.

cutoff is cycles per latent pixel (Nyquist .5), fixed before generation.
"""
    height, width = gradient.shape[-2:]
    fy = torch.fft.fftfreq(height, device=gradient.device)[:, None]
    fx = torch.fft.rfftfreq(width, device=gradient.device)[None, :]
    mask = fy.square() + fx.square() <= cutoff ** 2
    spectrum = torch.fft.rfft2(gradient.float(), norm='ortho')
    return torch.fft.irfft2(spectrum * mask, s=(height, width), norm='ortho')


def state_update(native_next, gradient, magnitude, lowpass=False):
    direction = spatial_lowpass(gradient) if lowpass else gradient.float()
    direction_rms = rms(direction)
    delta = -magnitude * rms(native_next) * direction / (direction_rms + 1e-8)
    updated = native_next.float() + delta
    if not torch.isfinite(updated).all():
        raise FloatingPointError('Nonfinite explicit state correction')
    return updated, direction


class StateSTGuidance(STGuidance):
    def __init__(self, *args, lowpass=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.lowpass = lowpass
        self.transmission = []

    def gradient(self, clean, index):
        start = time.perf_counter()
        dtype = self.pipe.vae.dtype
        self.pipe.vae.to(dtype=torch.float32)
        self.pipe.vae.enable_gradient_checkpointing()
        self.pipe.vae.decoder.gradient_checkpointing = False
        try:
            with torch.inference_mode(False), torch.enable_grad():
                z = clean.detach().clone().float()
                x = self.decode(z)
                input_hash = tensor_sha(x)
                gx, energy = self.scorer.gradient(x)
                del x
                z.requires_grad_(True)
                self.encoder.to('cpu'); torch.cuda.empty_cache()
                backward_start = time.perf_counter()
                with (Path(__file__).resolve().parents[2] / '.st-jepa-vae-backward.lock').open('a') as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    print('ST state guidance: VAE backward', index, flush=True)
                    with torch.autograd.graph.save_on_cpu(pin_memory=False):
                        decoded = self.decode(z, grad=True)
                        assert tensor_sha(decoded) == input_hash
                        gradient, = torch.autograd.grad(decoded, z, grad_outputs=gx)
                backward_seconds = time.perf_counter() - backward_start
                del gx, decoded, z
                self.encoder.to(clean.device)
                if not torch.isfinite(gradient).all():
                    raise FloatingPointError('Nonfinite energy gradient')
        finally:
            self.pipe.vae.disable_gradient_checkpointing()
            self.pipe.vae.to(dtype=dtype)
        return gradient, dict(energy_before=energy, input_sha256=input_hash,
                              vae_backward_seconds=backward_seconds,
                              gradient_seconds=time.perf_counter() - start)

    def step(self, model_output, old_pred_original_sample, timestep, timestep_back,
             sample, eta=0., generator=None, return_dict=False, **kwargs):
        index = self.index
        self.index += 1
        # Exactly one native step / native RNG consumption, before intervention.
        result = self.native(model_output, old_pred_original_sample, timestep,
                             timestep_back, sample, eta=eta, generator=generator,
                             return_dict=return_dict, **kwargs)
        if index not in self.steps or self.strength == 0:
            return result
        clean = clean_prediction(self.pipe.scheduler, model_output, timestep, sample)
        assert torch.equal(clean, result[1])
        rng = generator.get_state().clone()
        gradient, diagnostics = self.gradient(clean, index)
        assert torch.equal(rng, generator.get_state())
        updated, direction = state_update(result[0], gradient, self.strength, self.lowpass)
        delta = updated - result[0].float()
        cast_delta = updated.to(sample.dtype).float() - result[0].to(sample.dtype).float()
        record = dict(step_index=index, timestep=int(timestep), status='applied' if rms(delta)>0 else 'zero_gradient',
                      energy_after=None, energy_after_note='No clean-latent update performed; score final MP4 separately.',
                      update_space='native_next_noisy_latent', gradient_space='current_detached_clean_latent',
                      lowpass=self.lowpass, gradient_rms=float(rms(gradient)),
                      direction_retained_rms_fraction=float(rms(direction)/(rms(gradient)+1e-8)),
                      clean_latent_rms=float(rms(clean)), native_next_rms=float(rms(result[0])),
                      actual_correction_rms=float(rms(delta)),
                      relative_correction_rms=float(rms(delta)/(rms(result[0])+1e-8)),
                      after_cast_correction_rms=float(rms(cast_delta)),
                      after_cast_changed_fraction=float((cast_delta!=0).float().mean()),
                      history_policy='Retain native pre-intervention clean prediction; explicit state intervention',
                      native_history_verified=True, diffusion_rng_preserved=True, **diagnostics)
        self.records.append(record)
        self.transmission.append({k:record[k] for k in ['step_index','timestep','native_next_rms',
                                  'actual_correction_rms','relative_correction_rms',
                                  'after_cast_correction_rms','after_cast_changed_fraction']})
        with (self.folder/'guidance.jsonl').open('a') as stream:
            stream.write(json.dumps(record,allow_nan=False)+'\n')
        (self.folder/'scheduler_transmission.json').write_text(json.dumps(self.transmission,indent=2))
        print('ST state guidance',index,'actual next-state relative RMS',record['relative_correction_rms'],flush=True)
        return updated, result[1]
