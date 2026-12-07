"""Separate exploratory instrumentation; the frozen full-batch code is unchanged."""
import torch
from st_jepa_guidance import STGuidance, clean_prediction, native_clean_step
from st_jepa_score import rms


class ObservedSTGuidance(STGuidance):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.transmission = []

    def step(self, model_output, old_pred_original_sample, timestep, timestep_back,
             sample, eta=0., generator=None, return_dict=False, **kwargs):
        index = self.index
        reference = None
        if index in self.steps and self.strength != 0:
            clean = clean_prediction(self.pipe.scheduler, model_output, timestep, sample)
            # Same incoming state/history/noise, with only this update disabled.
            # This is NOT a separate unguided trajectory.
            private_rng = torch.Generator(device=generator.device)
            private_rng.set_state(generator.get_state())
            reference = native_clean_step(
                self.pipe.scheduler, clean, old_pred_original_sample, timestep,
                timestep_back, sample, eta=eta, generator=private_rng,
                return_dict=return_dict, **kwargs)
        result = super().step(model_output, old_pred_original_sample, timestep,
                              timestep_back, sample, eta=eta, generator=generator,
                              return_dict=return_dict, **kwargs)
        if reference is not None:
            difference = result[0].float() - reference[0].float()
            # Native pipeline casts the scheduler result to prompt embedding dtype.
            after_cast = result[0].to(sample.dtype).float() - reference[0].to(sample.dtype).float()
            self.transmission.append(dict(
                step_index=index, timestep=int(timestep),
                comparison='One-step counterfactual at the same incoming guided state; cloned diffusion RNG',
                clean_correction_rms=float(rms(result[1] - clean)),
                next_latent_delta_rms=float(rms(difference)),
                next_latent_relative_delta=float(rms(difference) / rms(reference[0]).clamp_min(1e-12)),
                clean_to_next_rms_ratio=float(rms(difference) / rms(result[1] - clean).clamp_min(1e-12)),
                cast_dtype=str(sample.dtype),
                after_cast_delta_rms=float(rms(after_cast)),
                after_cast_changed_fraction=float((after_cast != 0).float().mean()),
                after_cast_alignment=float(torch.nn.functional.cosine_similarity(
                    difference.flatten(), after_cast.flatten(), dim=0)),
            ))
            from run_threeway_videophy import save
            save(self.folder / 'scheduler_transmission.json', self.transmission)
        return result
