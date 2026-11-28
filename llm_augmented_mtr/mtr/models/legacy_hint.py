"""Legacy hint parameter layout with an explicit, unverified forward candidate.

The codebook and weighting come from the author's Jan/Feb 2024 experiment notes.
Shapes/layers come from the released checkpoint. Forward options remain explicit
because a state_dict does not record them. This module does not construct hints
from future ground truth or choose a validation split.
"""
import torch
from torch import nn

CODEBOOK = {
    'STATIONARY': [0., 0., 0., 0.],
    'STRAIGHT': [0., 0., 0., 1.],
    'STRAIGHT_LEFT': [0., 0., 1., 1.],
    'STRAIGHT_RIGHT': [0., 1., 0., 1.],
    'LEFT_TURN': [0., 0., 1., 0.],
    'RIGHT_TURN': [0., 1., 0., 0.],
    'LEFT_U_TURN': [1., 0., 1., 0.],
    'RIGHT_U_TURN': [1., 1., 0., 0.],
}


def encode_ranked_intentions(labels):
    """Weighted original codebook, weights n..1 normalized to sum to one."""
    if not isinstance(labels, (list, tuple)) or not labels:
        raise ValueError('at least one ordered intent label is required')
    normalized = []
    for label in labels:
        if not isinstance(label, str):
            raise ValueError('intent labels must be strings')
        label = label.strip().upper().replace('-', '_')
        if label not in CODEBOOK:
            raise ValueError('unknown intent: ' + label)
        normalized.append(label)
    if len(set(normalized)) != len(normalized):
        raise ValueError('duplicate intentions are ambiguous; clean the input first')
    n = len(normalized)
    denominator = n * (n + 1) / 2
    return [sum((n-i) * CODEBOOK[label][j] for i,label in enumerate(normalized)) / denominator
            for j in range(4)]


class LegacyHintCandidate(nn.Module):
    """Names/shapes match motion_decoder.intention_hint_* in epoch_29.

    No forward defaults: caller must choose settings not recoverable from weights.
    Forward takes explicit [batch, tokens, 4] hints and [batch, queries, 512]
    query content; no assumption about how the full MTR should initialize queries.
    """
    def __init__(self, *, nhead, activation, norm_first, dropout, layer_norm_eps):
        super().__init__()
        self.assumptions = dict(nhead=nhead, activation=activation, norm_first=norm_first,
                                dropout=dropout, layer_norm_eps=layer_norm_eps,
                                batch_first=False, integration='caller_supplied_query_content')
        self.intention_hint_hand_encode_align_layer = nn.Linear(4, 512)
        layer = nn.TransformerDecoderLayer(d_model=512, nhead=nhead,
            dim_feedforward=1024, dropout=dropout, activation=activation,
            layer_norm_eps=layer_norm_eps, batch_first=False, norm_first=norm_first)
        self.intention_hint_decoder = nn.TransformerDecoder(layer, num_layers=3)

    def load_legacy_state(self, state):
        prefix = 'motion_decoder.'
        selected = {key[len(prefix):]: value for key,value in state.items()
                    if key.startswith((prefix+'intention_hint_decoder.',
                                       prefix+'intention_hint_hand_encode_align_layer.'))}
        # No key filtering by shape and no strict=False fallback.
        return self.load_state_dict(selected, strict=True)

    def forward(self, hints, query_content):
        if hints.ndim != 3 or hints.shape[-1] != 4 or hints.shape[1] == 0:
            raise ValueError('hints must have shape [batch, nonempty_tokens, 4]')
        if query_content.ndim != 3 or query_content.shape[-1] != 512 or query_content.shape[1] == 0:
            raise ValueError('query_content must have shape [batch, nonempty_queries, 512]')
        if hints.shape[0] != query_content.shape[0]:
            raise ValueError('hint/query batch sizes differ')
        if not torch.isfinite(hints).all() or not torch.isfinite(query_content).all():
            raise ValueError('hint/query contains non-finite values')
        memory = self.intention_hint_hand_encode_align_layer(hints).transpose(0, 1)
        return self.intention_hint_decoder(query_content.transpose(0, 1), memory).transpose(0, 1)
