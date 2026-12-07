"""Load the released VideoREPA-5B LoRA using the repository's alignment classes."""
import hashlib
from pathlib import Path

LORA_SHA256 = 'f2d45a9a04c178eb53bae6f0ace42869d69e48e643565fec955125ac51a44127'
LORA_REVISION = '5438a0208c973fa5bec7d74486694f03e72ec939'


def alignment_transformer_from_base(base, align_layer=18, align_dims=None, projector_dim=2048):
    """Transfer every base tensor exactly; only unused alignment heads are new.

    The pinned Diffusers non-low-memory loader cannot load sharded checkpoints.
    Loading the base normally and assigning its tensors avoids that code path.
    """
    import torch
    from models.cogvideox_align import CogVideoXTransformer3DModelAlign
    with torch.device('meta'):
        model = CogVideoXTransformer3DModelAlign.from_config(dict(base.config),
            align_layer=align_layer, align_dims=align_dims or [768], projector_dim=projector_dim)
    state = base.state_dict()
    expected_missing = {k for k in model.state_dict() if
        k.startswith(('projectors.', 'downsampler_cogvideo_output.'))}
    result = model.load_state_dict(state, strict=False, assign=True)
    if set(result.missing_keys) != expected_missing or result.unexpected_keys:
        raise RuntimeError(f'Incomplete base-to-alignment transfer: {result}')
    if any(model.state_dict()[k].data_ptr() != v.data_ptr() for k, v in state.items()):
        raise RuntimeError('Base checkpoint tensors changed during conversion')
    # Nonpersistent positional buffers are not present in state_dict.
    for name, buffer in base.named_buffers():
        parent, _, key = name.rpartition('.')
        model.get_submodule(parent)._buffers[key] = buffer
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        for head in (model.projectors, model.downsampler_cogvideo_output):
            head.to_empty(device='cpu').to(dtype=base.dtype)
            for module in head.modules():
                if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
                    module.reset_parameters()
    if any(p.is_meta or p.dtype != base.dtype for p in model.parameters()):
        raise RuntimeError('Incomplete alignment model materialization')
    if any(b.is_meta for b in model.buffers()):
        raise RuntimeError('Unmaterialized alignment buffer')
    return model


def load_videorepa_5b(model_path, lora_path, dtype):
    import torch
    from diffusers import CogVideoXTransformer3DModel
    from safetensors import safe_open
    from models.cogvideox_align import CogVideoXPipelineAlign, CogVideoXTransformer3DModelAlign

    file = Path(lora_path) / 'pytorch_lora_weights.safetensors'
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != LORA_SHA256:
        raise ValueError('VideoREPA-5B adapter differs from the pinned official release')
    targets = ['to_q', 'to_k', 'to_v', 'to_out.0']
    expected = {f'transformer.transformer_blocks.{i}.attn1.{target}.lora_{side}.weight'
                for i in range(42) for target in targets for side in ['A', 'B']}
    with safe_open(file, framework='pt', device='cpu') as weights:
        if set(weights.keys()) != expected:
            raise ValueError('Unexpected adapter keys or missing attention blocks')
        if any(weights.get_slice(k).get_shape()[0] != 128 for k in expected if '.lora_A.' in k):
            raise ValueError('Unexpected LoRA rank')
    base = CogVideoXTransformer3DModel.from_pretrained(
        str(model_path), subfolder='transformer', torch_dtype=dtype, local_files_only=True)
    transformer = alignment_transformer_from_base(base)
    del base
    pipe = CogVideoXPipelineAlign.from_pretrained(
        str(model_path), transformer=transformer, torch_dtype=dtype, local_files_only=True)
    before = transformer.transformer_blocks[0].attn1.to_q.weight.detach().float().clone()
    pipe.load_lora_weights(str(lora_path), weight_name=file.name, adapter_name='videorepa')
    pipe.fuse_lora(components=['transformer'], lora_scale=64 / 128)
    after = transformer.transformer_blocks[0].attn1.to_q.weight.detach().float()
    delta = float((after - before).norm())
    if not torch.isfinite(after).all() or delta <= 0:
        raise RuntimeError('LoRA fusion did not produce a finite, nonzero weight change')
    return pipe, dict(repo_id='aHapBean/VideoREPA', revision=LORA_REVISION,
        file=str(file), sha256=digest, key_count=len(expected), rank=128, alpha=64,
        fusion_scale=0.5, first_attention_q_weight_delta_norm=delta,
        base_tensor_transfer='Exact shared storage assignment, verified for every checkpoint tensor',
        transformer_class=type(transformer).__name__, pipeline_class=type(pipe).__name__,
        note='Official LoRA; alignment projection outputs are unused during generation; no PC-driven coefficient tuning')
