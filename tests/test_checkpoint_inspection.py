"""Metadata classification without torch/CUDA or downloading large weights."""
import importlib.util
import unittest
from pathlib import Path

path = Path(__file__).resolve().parents[1] / 'llm_augmented_mtr/tools/inspect_checkpoint.py'
spec = importlib.util.spec_from_file_location('inspect_mtr_checkpoint', path)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


class TensorMetadata:
    def __init__(self, shape):
        self.shape = shape
        self.dtype = 'torch.float32'


class InspectionTests(unittest.TestCase):
    def test_shapes_and_families_without_forward_claims(self):
        legacy = {'motion_decoder.intention_hint_hand_encode_align_layer.weight': TensorMetadata((512, 17))}
        report = module.describe_state(legacy)
        self.assertEqual(report['architecture_signature'], 'legacy_intention_hint')
        self.assertEqual(report['state_tensor_elements'], 512 * 17)
        self.assertEqual(report['augmentation_tensors'][0]['shape'], [512, 17])
        current = {'module.motion_decoder.context_proj_layer.0.weight': TensorMetadata((512, 17))}
        self.assertEqual(module.describe_state(current)['architecture_signature'], 'current_context_projection')
        self.assertEqual(module.describe_state(dict(legacy, **current))['architecture_signature'], 'mixed_legacy_and_current')
        self.assertEqual(module.describe_state({'buffer': TensorMetadata(())})['state_tensor_elements'], 1)
        self.assertTrue(report['limitations'])

    def test_reject_non_tensor_or_empty_state(self):
        for state in ({}, {'model': 'not a tensor'}):
            with self.assertRaises(ValueError):
                module.describe_state(state)


if __name__ == '__main__':
    unittest.main()
