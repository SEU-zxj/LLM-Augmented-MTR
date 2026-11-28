"""Export tensor names/shapes to diagnose checkpoint architecture; never runs inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def describe_state(state):
    """Describe a state dict, without inventing a forward graph from its tensors."""
    tensors = []
    for name, tensor in sorted(state.items()):
        if not isinstance(name, str) or not hasattr(tensor, 'shape') or not hasattr(tensor, 'dtype'):
            raise ValueError('expected string keys mapped to tensors in model_state/state_dict')
        shape = [int(x) for x in tensor.shape]
        tensors.append(dict(name=name, shape=shape, dtype=str(tensor.dtype), elements=math.prod(shape)))
    if not tensors:
        raise ValueError('empty state dict')
    names = [x['name'] for x in tensors]
    legacy = any('motion_decoder.intention_hint_decoder.' in name or
                 'motion_decoder.intention_hint_hand_encode_align_layer.' in name for name in names)
    current = any('motion_decoder.context_proj_layer.' in name for name in names)
    family = ('mixed_legacy_and_current' if legacy and current else
              'legacy_intention_hint' if legacy else
              'current_context_projection' if current else 'not_identified')
    return dict(architecture_signature=family, tensor_count=len(tensors),
                state_tensor_elements=sum(x['elements'] for x in tensors),
                # Includes buffers; do not describe this as trainable parameter count.
                augmentation_tensors=[x for x in tensors if any(k in x['name'] for k in
                    ('intention_hint_', 'context_proj_layer'))], tensors=tensors,
                limitations=['Tensor names/shapes do not uniquely determine the forward graph.',
                             'No inferred input label order, normalization, masking or validation split.',
                             'A successful state_dict load alone is not reproduction validation.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('output already exists; choose a new path')
    try:
        import torch
        # No unrestricted pickle fallback. Use a current PyTorch installation.
        checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError('checkpoint must be a state dict or contain model_state/state_dict')
        if 'model_state' in checkpoint:
            state = checkpoint['model_state']
        elif 'state_dict' in checkpoint:
            state = checkpoint['state_dict']
        else:
            state = checkpoint
        if not isinstance(state, dict):
            raise ValueError('model state is not a dictionary')
        report = describe_state(state)
        digest = hashlib.sha256()
        with args.checkpoint.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        report['checkpoint_sha256'] = digest.hexdigest()
        report['checkpoint_bytes'] = args.checkpoint.stat().st_size
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2); stream.write('\n')
    except Exception as exc:
        parser.exit(1, 'Could not inspect checkpoint safely: {}\n'
                    'Use a current PyTorch environment; do not disable weights_only to bypass errors.\n'.format(exc))
    print('Wrote {} tensor descriptions; signature: {}'.format(report['tensor_count'], report['architecture_signature']))


if __name__ == '__main__':
    main()
