import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from laplace_portable.__main__ import read_config


class PortableTests(unittest.TestCase):
    def config(self, root, value):
        path = root / 'config with spaces.json'
        path.write_text(json.dumps(value), encoding='utf-8')
        return path

    def example(self):
        return dict(schema='LAPLACE_PORTABLE_RUN_V1', arguments=dict(
            phase='fit', output='run with spaces', bank='input.pt', method='LA', device='cpu'),
            paths=dict(records_root='records'))

    def test_paths_resolve_against_config_and_no_shell_string(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            result = read_config(self.config(root, self.example()))
            argv = result['argv']
            self.assertEqual(argv[argv.index('--output')+1], str((root/'run with spaces').resolve()))
            self.assertEqual(result['environment_paths']['LAPLACE_RECORDS_ROOT'], str((root/'records').resolve()))
            self.assertIsInstance(argv, list)

    def test_unknown_scientific_option_and_ambiguous_boolean_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for field, value in [('loss_override', 'anything'), ('temperature', True), ('diagnostic', 'false')]:
                example = self.example()
                example['arguments'][field] = value
                with self.assertRaises(ValueError):
                    read_config(self.config(root, example))

    def test_local_policy_denies_and_rejects_string_booleans(self):
        from revision_benchmark_v3.permissions import require_execution
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'policy.json'
            value = dict(schema='LAPLACE_LOCAL_EXECUTION_POLICY_V1', policy_id='test',
                         allowed_operations=dict(fit=False, predict=False, posterior=False, OOD=False))
            path.write_text(json.dumps(value), encoding='utf-8')
            with patch.dict(os.environ, {'LAPLACE_EXECUTION_POLICY': str(path)}):
                with self.assertRaises(PermissionError):
                    require_execution('fit')
                value['allowed_operations']['fit'] = 'true'
                path.write_text(json.dumps(value), encoding='utf-8')
                with self.assertRaises(ValueError):
                    require_execution('fit')

    def test_records_relocation_keeps_frozen_SHA_and_source_pointer_checks(self):
        import importlib
        root = os.environ.get('LAPLACE_TEST_RECORDS_ROOT')
        if not root:
            self.skipTest('Provide LAPLACE_TEST_RECORDS_ROOT for archived metadata validation')
        with patch.dict(os.environ, {'LAPLACE_RECORDS_ROOT': root}):
            import revision_benchmark_v3.temperature_policy as temp
            import revision_benchmark_v3.support_temperature as support
            import revision_benchmark_v3.flowers_temperature_extension as flowers
            import revision_benchmark_v3.imagenet_temperature_extension as imagenet
            modules = [temp, support, flowers, imagenet]
            try:
                for module in modules:
                    importlib.reload(module)
                rows, _ = temp._registry()
                self.assertEqual(len(rows), 72)
                for row in rows.values():
                    self.assertTrue(temp._source_verify(row)['source_file_SHA_and_pointer_reverified'])
                self.assertEqual(len(flowers.registry_extension()[0]), 18)
                self.assertEqual(len(imagenet.registry_extension()[0]), 18)
                self.assertEqual(support._protocol()['sha256'], support.PROTOCOL_SHA256)
            finally:
                # Explicitly clear the temporary override while reloading defaults.
                with patch.dict(os.environ):
                    os.environ.pop('LAPLACE_RECORDS_ROOT', None)
                    for module in modules:
                        importlib.reload(module)


if __name__ == '__main__':
    unittest.main()
