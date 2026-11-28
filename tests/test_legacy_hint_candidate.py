"""CPU tests for the recovered codebook and explicit forward candidate."""
import importlib.util
import unittest

HAS_TORCH = importlib.util.find_spec('torch') is not None
if HAS_TORCH:
    import torch
    from legacy_reconstruction.hint_candidate import CODEBOOK, LegacyHintCandidate, encode_ranked_intentions


@unittest.skipUnless(HAS_TORCH, 'requires PyTorch; run on debug')
class LegacyCandidateTests(unittest.TestCase):
    def test_original_codebook_and_rank_weighting(self):
        self.assertEqual(encode_ranked_intentions(['LEFT-TURN']), [0,0,1,0])
        self.assertEqual(encode_ranked_intentions(['STRAIGHT', 'LEFT_TURN', 'LEFT_U_TURN']),
                         [1/6,0,3/6,3/6])
        self.assertEqual(encode_ranked_intentions(['STATIONARY']), [0,0,0,0])
        for value in ([], ['UNKNOWN'], ['STRAIGHT', 'STRAIGHT']):
            with self.assertRaises(ValueError): encode_ranked_intentions(value)

    def test_forward_contract_and_context_effect(self):
        torch.manual_seed(17)
        torch.set_num_threads(2)
        model = LegacyHintCandidate(nhead=8, activation='relu', norm_first=False,
                                    dropout=.1, layer_norm_eps=1e-5).eval()
        hints = torch.tensor([[CODEBOOK['STRAIGHT']], [CODEBOOK['LEFT_TURN']]])
        queries = torch.zeros(2, 3, 512)
        with torch.no_grad():
            out = model(hints, queries)
            repeated = model(hints, queries)
        self.assertEqual(tuple(out.shape), (2,3,512))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.equal(out, repeated))
        self.assertFalse(torch.allclose(out[0], out[1]))
        with self.assertRaises(ValueError): model(torch.zeros(2,1,17), queries)

    def test_missing_parameter_cannot_load(self):
        model = LegacyHintCandidate(nhead=8, activation='relu', norm_first=False,
                                    dropout=.1, layer_norm_eps=1e-5)
        state={'motion_decoder.'+k:v for k,v in model.state_dict().items()}
        state.pop(next(iter(state)))
        with self.assertRaises(RuntimeError): model.load_legacy_state(state)


if __name__ == '__main__': unittest.main()
