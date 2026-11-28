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
    cfg_from_yaml_file(str(root / 'llm_augmented_mtr/tools/cfgs/waymo/mtr+20_percent_data_legacy_candidate.yaml'), cfg)
    cfg.MODEL.GENERATE_EMBEDDING = False
    cfg.MODEL.MOTION_DECODER.LOAD_CONTEXT_DATA = True
    cfg.MODEL.MOTION_DECODER.LEGACY_NHEAD = args.nhead_assumption
    with patch.object(torch.Tensor, 'cuda', lambda value, *a, **kw: value):
        model = MotionTransformer(cfg.MODEL).cpu()
    hint = LegacyHintCandidate(nhead=args.nhead_assumption, activation='relu',
                              norm_first=False, dropout=.1, layer_norm_eps=1e-5)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    state = checkpoint['model_state']
    loaded = model.load_state_dict(state, strict=True)
    # Exercise the actual public loader's strict legacy path as well.
    import logging
    logger = logging.getLogger('legacy_candidate_check')
    model.load_params_from_file(str(args.checkpoint), logger, to_cpu=True)
    bad_state = dict(state)
    bad_state.pop(next(iter(bad_state)))
    rejected_missing = False
    with patch.object(torch, 'load', return_value={'model_state': bad_state}):
        try:
            model.load_params_from_file(str(args.checkpoint), logger, to_cpu=True)
        except RuntimeError:
            rejected_missing = True
    assert rejected_missing, 'Legacy loader must never accept missing parameters'
    torch.set_num_threads(2)
    model.eval()
    weights = torch.zeros(2, 4, 8)
    weights[0, 0, [1, 4, 6]] = torch.tensor([3., 2., 1.])
    weights[1, 0, 5] = 1.
    batch = {'track_intentions': weights,
             'center_objects_type': ['TYPE_VEHICLE', 'TYPE_PEDESTRIAN']}
    with torch.no_grad():
        context = model.motion_decoder.encode_context(batch)
        again = model.motion_decoder.encode_context(batch)
    assert tuple(context.shape) == (2, 64, 512)
    assert torch.isfinite(context).all() and torch.equal(context, again)
    # Empty/negative retrieval inputs fail before inference, without GT fallback.
    for invalid in (torch.zeros_like(weights), -torch.ones_like(weights)):
        try:
            model.motion_decoder.encode_context(dict(batch, track_intentions=invalid))
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid intent input was accepted')
    # The original decoder still takes the same 17D path after hook extraction.
    import copy
    normal_cfg = copy.deepcopy(cfg.MODEL)
    normal_cfg.MOTION_DECODER.NAME = 'MTRDecoder'
    with patch.object(torch.Tensor, 'cuda', lambda value, *a, **kw: value):
        normal = MotionTransformer(normal_cfg).cpu().eval()
    normal_input = dict(track_intentions=weights,
                        track_affordances=torch.zeros(2,4,4),
                        track_scenarios=torch.zeros(2,4,5))
    with torch.no_grad():
        adapted = normal.motion_decoder.encode_context(normal_input)
        original_formula = torch.cat([normal_input[k] for k in (
            'track_intentions','track_affordances','track_scenarios')],dim=-1)
        original_formula = original_formula.repeat(1,16,1).view(128,17)
        expected = normal.motion_decoder.context_proj_layer(original_formula).view(2,64,512)
    assert torch.equal(adapted, expected), 'Original context projection path changed'
    rejected_wrong_decoder = False
    try:
        normal.load_params_from_file(str(args.checkpoint), logger, to_cpu=True)
    except RuntimeError as exc:
        rejected_wrong_decoder = 'Legacy intention-hint checkpoint' in str(exc)
    assert rejected_wrong_decoder
    report = dict(scope='production_legacy_factory_loader_and_context_adapter',checkpoint_tensors=len(state),
        model_tensors=len(model.state_dict()),missing_keys=loaded.missing_keys,
        unexpected_keys=loaded.unexpected_keys,
        actual_shapes_match=True,public_strict_loader_tested=True,
        missing_parameter_rejected=rejected_missing,
        original_decoder_context_unchanged=True,wrong_decoder_rejected=True,context_adapter_output=list(context.shape),
        context_adapter_finite=True,context_adapter_repeat_equal=True,
        full_forward_ran=False,waymo_evaluation_ran=False,
        constructor_only_cuda_stubs=True,
        assumptions=dict(hint.assumptions, query_seed=cfg.MODEL.MOTION_DECODER.LEGACY_QUERY_SEED,
                         memory_repeat=cfg.MODEL.MOTION_DECODER.LEGACY_MEMORY_REPEAT,
                         retrieval_rank=cfg.MODEL.MOTION_DECODER.LEGACY_RETRIEVAL_RANK),
        limitations=['All parameters matching does not verify the legacy forward graph.',
                     'CUDA operators were not compiled or executed.',
                     'Original hand-coded input semantics and evaluation data must be verified separately.'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
