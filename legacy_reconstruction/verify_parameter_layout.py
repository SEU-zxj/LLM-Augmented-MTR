"""CONSTRUCTOR-ONLY verification: no full MTR forward or CUDA evaluation.

Optional CUDA imports and constructor .cuda() are isolated solely for creating
CPU parameter modules. This is NOT a runtime fallback for the model's operators.
"""
import argparse
import json
from pathlib import Path
import sys
import types
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--nhead-assumption', type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists')
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root), str(root / '.recovery-deps'), str(root / 'llm_augmented_mtr')]
    import torch
    # Stubs cannot perform any kernel operation and are never used for forward.
    # Constructor verification only needs the pure PyTorch parameter definitions.
    class UnavailableExtension(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith('__'):
                raise AttributeError(name)
            raise RuntimeError('CUDA kernels are unavailable in constructor-only validation')
    for name in ('mtr.ops.knn.knn_cuda', 'mtr.ops.attention.attention_cuda'):
        sys.modules[name] = UnavailableExtension(name)
    from mtr.config import cfg, cfg_from_yaml_file
    from mtr.models.model import MotionTransformer
    from legacy_reconstruction.hint_candidate import LegacyHintCandidate
    cfg_from_yaml_file(str(root / 'llm_augmented_mtr/tools/cfgs/waymo/mtr+20_percent_data_llm_augmented.yaml'), cfg)
    cfg.MODEL.GENERATE_EMBEDDING = False
    cfg.MODEL.MOTION_DECODER.LOAD_CONTEXT_DATA = True
    with patch.object(torch.Tensor, 'cuda', lambda value, *a, **kw: value):
        model = MotionTransformer(cfg.MODEL).cpu()
    # Replace just the current-context modules with checkpoint-shaped legacy ones.
    # No recovered integration/forward is claimed or invoked here.
    del model.motion_decoder.context_proj_layer
    hint = LegacyHintCandidate(nhead=args.nhead_assumption, activation='relu',
                              norm_first=False, dropout=.1, layer_norm_eps=1e-5)
    model.motion_decoder.intention_hint_hand_encode_align_layer = hint.intention_hint_hand_encode_align_layer
    model.motion_decoder.intention_hint_decoder = hint.intention_hint_decoder
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    state = checkpoint['model_state']
    loaded = model.load_state_dict(state, strict=True)
    report = dict(scope='full_parameter_layout_only',checkpoint_tensors=len(state),
        model_tensors=len(model.state_dict()),missing_keys=loaded.missing_keys,
        unexpected_keys=loaded.unexpected_keys,
        actual_shapes_match=True,full_forward_ran=False,waymo_evaluation_ran=False,
        constructor_only_cuda_stubs=True,
        assumptions=hint.assumptions,
        limitations=['All parameters matching does not verify the legacy forward graph.',
                     'CUDA operators were not compiled or executed.',
                     'Original hand-coded input semantics and evaluation data must be verified separately.'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
