"""Direction-only experiments for concentrated clean-energy gradients.

These are sign-preserving preconditioners, not new density estimators.
Global post-DPM correction RMS and schedule remain matched to raw guidance.
"""
import torch
from st_jepa_state_guidance import StateSTGuidance
from st_jepa_score import rms


def concentration(g):
    assert g.ndim == 5 and g.shape[0] == 1  # B,F,C,H,W
    e = g.double().square()
    total = e.sum()
    if total == 0:
        return dict(zero=True, channel_energy_fractions=None, top_one_percent_energy_fraction=None)
    return dict(zero=False,
                channel_energy_fractions=(e.sum((0,1,3,4))/total).cpu().tolist(),
                temporal_energy_fractions=(e.sum((0,2,3,4))/total).cpu().tolist(),
                top_one_percent_energy_fraction=float(e.flatten().topk(max(1,g.numel()//100)).values.sum()/total),
                maximum_over_rms=float(g.abs().max()/(rms(g)+1e-12)))


def precondition(g, mode):
    g = g.float()
    if not torch.isfinite(g).all():
        raise FloatingPointError('Nonfinite raw energy gradient')
    if mode == 'clip3':
        limit = 3 * rms(g)
        result = g.clamp(-limit,limit)
        detail = dict(clip_limit=float(limit), clipped_fraction=float((g.abs()>limit).float().mean()))
    elif mode == 'channelcap10':
        channel_rms = g.square().mean((0,1,3,4),keepdim=True).sqrt()
        positive = channel_rms[channel_rms>0]
        target = positive.median() if positive.numel() else g.new_zeros(())
        # Only attenuate dominant channels. No division by almost-zero channels,
        # no channel is removed; relative gains are capped at 10:1.
        gains = (target/(channel_rms+1e-12)).clamp(.1,1.)
        result = g*gains
        detail = dict(channel_gains=gains.flatten().cpu().tolist(),target_channel_rms=float(target))
    else:
        raise ValueError(mode)
    dot = float((g.double()*result.double()).sum())
    assert dot>=0  # -result is a local clean-space descent direction.
    return result, dict(mode=mode, raw=concentration(g), transformed=concentration(result),
                        clean_space_gradient_dot_direction=dot,
                        cosine_with_raw=float(torch.nn.functional.cosine_similarity(g.flatten(),result.flatten(),dim=0)),
                        **detail)


class BalancedStateGuidance(StateSTGuidance):
    def __init__(self,*args,direction_mode,**kwargs):
        super().__init__(*args,**kwargs)
        assert not self.lowpass
        self.direction_mode=direction_mode

    def gradient(self,clean,index):
        raw,diagnostics=super().gradient(clean,index)
        direction,info=precondition(raw,self.direction_mode)
        diagnostics['direction_preconditioning']=info
        return direction,diagnostics
