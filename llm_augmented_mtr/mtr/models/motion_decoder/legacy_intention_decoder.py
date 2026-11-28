"""Experimental old-checkpoint inference using the recovered original codebook."""
import copy
import warnings
import torch
from .mtr_decoder import MTRDecoder
from mtr.models.legacy_hint import CODEBOOK, LegacyHintCandidate
from LLM_integrate.embedding.embedding_format import intention_type_decode_dict


class LegacyIntentionMTRDecoder(MTRDecoder):
    requires_strict_checkpoint = True

    def __init__(self, in_channels, config):
        if not config.get('LEGACY_RECONSTRUCTION_ACKNOWLEDGED', False):
            raise ValueError('Use the explicit legacy candidate config and review its assumptions first')
        for key in ['LEGACY_NHEAD', 'LEGACY_ACTIVATION', 'LEGACY_NORM_FIRST',
                    'LEGACY_LAYER_NORM_EPS', 'LEGACY_DROPOUT', 'LEGACY_QUERY_SEED',
                    'LEGACY_MEMORY_REPEAT', 'LEGACY_RETRIEVAL_RANK']:
            if key not in config:
                raise ValueError('Explicit legacy setting required: ' + key)
        if config.LEGACY_QUERY_SEED not in ('zeros', 'intention_query'):
            raise ValueError('LEGACY_QUERY_SEED must be zeros or intention_query')
        if config.LEGACY_MEMORY_REPEAT not in ('single', 'queries'):
            raise ValueError('LEGACY_MEMORY_REPEAT must be single or queries')
        if config.LEGACY_RETRIEVAL_RANK < 0:
            raise ValueError('LEGACY_RETRIEVAL_RANK cannot be negative')
        base = copy.deepcopy(config)
        base.LOAD_CONTEXT_DATA = False
        super().__init__(in_channels, base)
        self.model_cfg = config
        hint = LegacyHintCandidate(nhead=config.LEGACY_NHEAD,
            activation=config.LEGACY_ACTIVATION, norm_first=config.LEGACY_NORM_FIRST,
            dropout=config.LEGACY_DROPOUT, layer_norm_eps=config.LEGACY_LAYER_NORM_EPS)
        self.intention_hint_hand_encode_align_layer = hint.intention_hint_hand_encode_align_layer
        self.intention_hint_decoder = hint.intention_hint_decoder
        warnings.warn('Experimental legacy reconstruction: strict weight compatibility does not '
                      'establish historical forward equivalence or Table III reproduction.', RuntimeWarning)

    def encode_context(self, input_dict):
        # Reuse the public context file: select one retrieved intent list, ignore
        # affordance/scenario channels absent from this checkpoint, then map to 4D.
        weights = input_dict['track_intentions']
        if weights.ndim != 3 or weights.shape[-1] != 8:
            raise ValueError('Legacy retrieval adapter expects [agents, window, 8] intent weights')
        rank = self.model_cfg.LEGACY_RETRIEVAL_RANK
        if rank >= weights.shape[1]:
            raise ValueError('Requested legacy retrieval rank is outside the context window')
        weights = weights[:, rank, :]
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('Intent weights must be finite and nonnegative')
        total = weights.sum(dim=-1, keepdim=True)
        if (total <= 0).any():
            raise ValueError('Empty intent list; do not silently substitute future GT')
        codebook = weights.new_tensor([CODEBOOK[intention_type_decode_dict[i]] for i in range(8)])
        hints = ((weights / total) @ codebook).unsqueeze(1)
        intention_query, _ = self.get_motion_query(input_dict['center_objects_type'])
        # get_motion_query is [queries, agents, 512]. These integration choices are
        # explicit hypotheses in the config, not inferred from a successful load.
        query = intention_query.transpose(0, 1)
        if self.model_cfg.LEGACY_QUERY_SEED == 'zeros':
            query = torch.zeros_like(query)
        if self.model_cfg.LEGACY_MEMORY_REPEAT == 'queries':
            hints = hints.repeat(1, query.shape[1], 1)
        return LegacyHintCandidate.forward(self, hints, query)

    def forward(self, batch_dict):
        if self.training:
            raise RuntimeError('Legacy reconstruction is inference-only; call model.eval()')
        return super().forward(batch_dict)
