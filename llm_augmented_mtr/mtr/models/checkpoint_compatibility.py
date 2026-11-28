"""Checks for the known legacy intention-hint / retrieval-context mismatch."""


def validate_context_checkpoint(model_state, checkpoint_state):
    expects_context = any(key.startswith('motion_decoder.context_proj_layer.') for key in model_state)
    legacy_keys = [key for key in checkpoint_state if key.startswith((
        'motion_decoder.intention_hint_decoder.',
        'motion_decoder.intention_hint_hand_encode_align_layer.',
    ))]
    if expects_context and legacy_keys:
        raise RuntimeError(
            'Legacy intention-hint checkpoint cannot be loaded into the current '
            'retrieval-context decoder (context_proj_layer). Ignoring unmatched '
            'keys would not reproduce the trained model. Use the matching legacy '
            'source/configuration and validation split, or a checkpoint trained '
            'with the current architecture. See GitHub issues #4 and #7.'
        )
