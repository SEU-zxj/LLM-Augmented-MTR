"""Offline pipeline regression tests; no API, torch, CUDA or WOMD download."""
import json
import importlib.util
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'llm_augmented_mtr/LLM_integrate/LLM_output'
sys.path.insert(0, str(SCRIPTS))
from aggregate_responses import aggregate_files, parse_response


def response(actions='STRAIGHT, LEFT-TURN'):
    return {'Actions': actions, 'Affordance': 'SLOW-ALLOW', 'Scenario_name': 'INTERSECTION'}


class AggregationTests(unittest.TestCase):
    def test_supported_response_encodings_and_labels(self):
        expected = parse_response(response())
        for content in (json.dumps(response()), repr(response()), '```json\n' + json.dumps(response()) + '\n```'):
            envelope = {'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}]}
            self.assertEqual(parse_response(envelope), expected)
        self.assertEqual(parse_response(response(['straight', 'left_turn']))['track_values'], ['STRAIGHT', 'LEFT-TURN'])

    def test_bad_responses_fail(self):
        for data in (response('INVENTED'), response(''), {'Actions': 'STRAIGHT'},
                     {'choices': []}, {'choices': [{'message': {'content': json.dumps(response())}, 'finish_reason': 'length'}]},
                     {'choices': [{'message': {'content': "__import__('os').system('false')"}}]}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_response(data)

    def test_track_alignment_and_duplicate_conflicts(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            paths = []
            for name, data in [('abc_11_V_LEFT_TURN.json', response('LEFT-TURN')),
                               ('abc_2_P_STRAIGHT.json', response('STRAIGHT')),
                               ('def_2_C_STATIONARY.json', response('STATIONARY'))]:
                path = folder / name
                path.write_text(json.dumps(data)); paths.append(path)
            result = aggregate_files(paths)
            self.assertEqual(result['abc']['track_ids'], [2, 11])
            self.assertEqual(result['abc']['track_values'], [['STRAIGHT'], ['LEFT-TURN']])
            duplicate = folder / 'nested' / paths[0].name
            duplicate.parent.mkdir(); duplicate.write_text(paths[0].read_text())
            self.assertEqual(aggregate_files(paths + [duplicate]), result)
            duplicate.write_text(json.dumps(response('RIGHT-TURN')))
            with self.assertRaisesRegex(ValueError, 'conflicting duplicate'):
                aggregate_files(paths + [duplicate])

    def test_cli_to_actual_downstream_pickles(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            inputs = folder / 'responses'; inputs.mkdir()
            for track, action in ((11, 'LEFT-TURN'), (2, 'STRAIGHT')):
                (inputs / ('abc_{}_V_STRAIGHT.json'.format(track))).write_text(json.dumps(
                    {'choices': [{'message': {'content': json.dumps(response(action))}, 'finish_reason': 'stop'}]}))
            raw = folder / 'raw'; output = raw / 'add_result_test.json'
            cmd = [sys.executable, str(SCRIPTS / 'aggregate_responses.py'), '--input-dir', str(inputs), '--output', str(output)]
            subprocess.run(cmd, check=True, capture_output=True)
            original = output.read_bytes()
            self.assertNotEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            self.assertEqual(output.read_bytes(), original)
            # A malformed late record must not partially replace a previous batch.
            bad = inputs / 'abc_7_V_STRAIGHT.json'; bad.write_text(json.dumps(response('UNKNOWN')))
            self.assertNotEqual(subprocess.run(cmd + ['--overwrite'], capture_output=True).returncode, 0)
            self.assertEqual(output.read_bytes(), original); bad.unlink()
            waymo = folder / 'waymo'; waymo.mkdir()
            scenario = dict(scenario_id='abc', timestamps_seconds=[0.0], current_time_index=0,
                            sdc_track_index=0, objects_of_interest=[], tracks_to_predict={
                                'track_index': [11, 2], 'difficulty': [1, 2], 'object_type': ['TYPE_VEHICLE', 'TYPE_PEDESTRIAN']})
            with (waymo / 'sample_abc.pkl').open('wb') as stream:
                pickle.dump(scenario, stream)
            converted = folder / 'converted'
            subprocess.run([sys.executable, str(SCRIPTS / 'format_convert.py'),
                            '--raw-data-dir', str(raw), '--validation-set-path', str(waymo),
                            '--output-dir', str(converted)], check=True, capture_output=True, cwd=folder)
            with (converted / 'context_file/llm_output_context.pkl').open('rb') as stream:
                context = pickle.load(stream)
            with (converted / 'info_file/llm_used_dataset_info.pkl').open('rb') as stream:
                info = pickle.load(stream)
            self.assertEqual(context['abc']['track_indexes'], [2, 11])
            self.assertEqual(context['abc']['track_intentions'], [['STRAIGHT'], ['LEFT_TURN']])
            self.assertEqual(info[0]['tracks_to_predict']['difficulty'], [2, 1])
            self.assertEqual(info[0]['tracks_to_predict']['object_type'], ['TYPE_PEDESTRIAN', 'TYPE_VEHICLE'])


class CheckpointCompatibilityTests(unittest.TestCase):
    def test_legacy_context_mismatch_fails_before_partial_load(self):
        # Import the pure guard without importing torch/CUDA or the mtr package.
        spec = importlib.util.spec_from_file_location('checkpoint_guard',
            ROOT / 'llm_augmented_mtr/mtr/models/checkpoint_compatibility.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        current = {'motion_decoder.context_proj_layer.0.weight': object()}
        legacy = {'motion_decoder.intention_hint_decoder.layers.0.weight': object()}
        with self.assertRaisesRegex(RuntimeError, 'Legacy intention-hint checkpoint'):
            module.validate_context_checkpoint(current, legacy)
        module.validate_context_checkpoint(current, current)
        # Baseline initialization remains supported by the existing partial loader.
        module.validate_context_checkpoint(current, {'context_encoder.weight': object()})


if __name__ == '__main__':
    unittest.main()
