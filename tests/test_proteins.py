"""Unit tests for UniProt outage resilience in utils.proteins."""
from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
import unittest
from unittest import mock

import requests


def _load_proteins_module():
    """Load utils/proteins.py directly without requiring bittensor/datasets at test time."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    mod_path = repo_root / "utils" / "proteins.py"

    # Provide lightweight stubs only if bittensor / datasets are absent in the test venv.
    fake_bt = types.ModuleType("bittensor")
    fake_bt.logging = types.SimpleNamespace(
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        error=lambda *a, **k: None,
        debug=lambda *a, **k: None,
    )
    fake_ds = types.ModuleType("datasets")
    fake_ds.load_dataset = lambda *a, **k: []

    with mock.patch.dict(sys.modules, {"bittensor": sys.modules.get("bittensor", fake_bt), "datasets": sys.modules.get("datasets", fake_ds)}):
        spec = importlib.util.spec_from_file_location("_test_utils_proteins", mod_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


class TestProteinsOutageResilience(unittest.TestCase):
    def setUp(self):
        self.proteins = _load_proteins_module()
        self.proteins._MEMORY_CACHE.clear()

    def test_uniprot_timeout_falls_back_to_hf_and_persists_disk_cache(self):
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            env = {"NOVA_PROTEIN_CACHE_DIR": tmpdir, "NOVA_UNIPROT_TIMEOUT": "1"}
            fake_hf = [{"Entry": "P05231", "Sequence": "MNSFSTSAFGPVAFSLGLLLVLPAAFPAPVPP"}]
            with (
                mock.patch.dict("os.environ", env),
                mock.patch.object(self.proteins.time, "sleep"),
                mock.patch.object(
                    self.proteins.requests,
                    "get",
                    side_effect=requests.Timeout("rest.uniprot.org timed out"),
                ) as mock_get,
                mock.patch.object(self.proteins, "load_dataset", return_value=fake_hf) as mock_hf,
            ):
                seq = self.proteins.get_sequence_from_protein_code("P05231", clip_interval=(0, 10))
                self.assertEqual(seq, "MNSFSTSAFG")
                self.assertEqual(mock_get.call_count, self.proteins._FETCH_ATTEMPTS)
                for call in mock_get.call_args_list:
                    self.assertEqual(call.kwargs.get("timeout"), 1.0)
                mock_hf.assert_called_once()

                # Simulate process restart (clear memory cache): disk cache must serve offline
                # without touching UniProt or Hugging Face even with a different clip_interval.
                self.proteins._MEMORY_CACHE.clear()
                mock_get.reset_mock()
                mock_hf.reset_mock()
                seq2 = self.proteins.get_sequence_from_protein_code("P05231", clip_interval=(27, 32))
                self.assertEqual(seq2, "APVPP")
                mock_get.assert_not_called()
                mock_hf.assert_not_called()

    def test_uniprot_503_retries_and_caches_full_sequence(self):
        import tempfile

        resp_503 = mock.Mock(status_code=503, text="Service Unavailable")
        resp_200 = mock.Mock(status_code=200, text=">sp|O15427|MOT4_HUMAN\nMGGAVVDE\nGPTGVKAP\n")

        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch.dict("os.environ", {"NOVA_PROTEIN_CACHE_DIR": tmpdir}),
                mock.patch.object(self.proteins.time, "sleep") as mock_sleep,
                mock.patch.object(self.proteins.requests, "get", side_effect=[resp_503, resp_200]) as mock_get,
            ):
                seq = self.proteins.get_sequence_from_protein_code("O15427")
                self.assertEqual(seq, "MGGAVVDEGPTGVKAP")
                self.assertEqual(mock_get.call_count, 2)
                mock_sleep.assert_called_once_with(self.proteins._FETCH_BACKOFF_SECONDS)
                self.assertTrue((pathlib.Path(tmpdir) / "O15427.fasta").is_file())

    def test_uniprot_404_skips_retries_and_returns_none_when_hf_missing(self):
        import tempfile

        resp_404 = mock.Mock(status_code=404, text="Not Found")
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch.dict("os.environ", {"NOVA_PROTEIN_CACHE_DIR": tmpdir}),
                mock.patch.object(self.proteins.time, "sleep") as mock_sleep,
                mock.patch.object(self.proteins.requests, "get", return_value=resp_404) as mock_get,
                mock.patch.object(self.proteins, "load_dataset", return_value=[]),
            ):
                self.assertIsNone(self.proteins.get_sequence_from_protein_code("NONEXISTENT"))
                mock_get.assert_called_once()
                mock_sleep.assert_not_called()

    def test_boltzgen_wrapper_writes_yaml_without_uniprot_call(self):
        """BoltzgenWrapper._write_yaml_files must not require rest.uniprot.org."""
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        wrapper_path = repo_root / "external_tools" / "boltzgen" / "src" / "boltzgen" / "boltzgen_wrapper.py"
        src = wrapper_path.read_text(encoding="utf-8")
        self.assertNotIn("get_sequence_from_protein_code", src)


if __name__ == "__main__":
    unittest.main()
