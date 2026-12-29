"""Unit tests for dynamic Boltz GPU spillover in utils/inference.py."""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
import types
import unittest
from unittest import mock

# Stub heavy optional imports (torch, bittensor) when running in a lightweight CI/local env
if "torch" not in sys.modules:
    _torch_stub = types.ModuleType("torch")
    _torch_stub.cuda = types.SimpleNamespace(device_count=lambda: 2)
    _torch_stub.get_num_threads = lambda: 1
    _torch_stub.get_num_interop_threads = lambda: 1
    sys.modules["torch"] = _torch_stub

if "bittensor" not in sys.modules:
    _bt_stub = types.ModuleType("bittensor")
    _bt_stub.logging = types.SimpleNamespace(
        info=lambda *a, **k: None,
        warning=lambda *a, **k: None,
        error=lambda *a, **k: None,
        debug=lambda *a, **k: None,
    )
    sys.modules["bittensor"] = _bt_stub

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_spec = importlib.util.spec_from_file_location(
    "nova_utils_inference",
    os.path.join(REPO_ROOT, "utils", "inference.py"),
)
inference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inference)


class _FakeRecvConn:
    """Thread-backed pipe receive end compatible with mp_connection.wait()."""

    def __init__(self) -> None:
        self._ready = threading.Event()
        self._value = None
        self._eof = False
        self.closed = False

    def _deliver(self, val) -> None:
        self._value = val
        self._ready.set()

    def _writer_closed(self) -> None:
        if not self._ready.is_set():
            self._eof = True
            self._ready.set()

    def close(self) -> None:
        self.closed = True

    def recv(self):
        self._ready.wait()
        if self._eof:
            raise EOFError("pipe closed")
        return self._value


class _FakeSendConn:
    """Thread-backed pipe send end; tracks parent vs child copies so parent close() does not EOF."""

    def __init__(self, recv: _FakeRecvConn) -> None:
        self._recv = recv
        self._refcount = 1  # parent holds 1; Process() bumps to 2 for child

    def _dup_for_child(self) -> "_FakeSendConn":
        self._refcount += 1
        return self

    def send(self, val) -> None:
        self._recv._deliver(val)

    def close(self) -> None:
        self._refcount -= 1
        if self._refcount <= 0:
            self._recv._writer_closed()


class _FakeProcess:
    def __init__(self, target, args, daemon=False):
        self._target = target
        self._args = args
        if args and isinstance(args[0], _FakeSendConn):
            args[0]._dup_for_child()
        self._killed = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.exitcode = None

    def _run(self):
        try:
            self._target(*self._args)
            self.exitcode = 0
        except BaseException:
            self.exitcode = 1

    def start(self):
        self._thread.start()

    def join(self, timeout=None):
        self._thread.join(timeout=timeout)

    def is_alive(self):
        return self._thread.is_alive()

    def kill(self):
        self._killed.set()
        conn = self._args[0]
        if isinstance(conn, _FakeSendConn):
            conn._recv._writer_closed()


class _FakeCtx:
    def Pipe(self, duplex=False):
        r = _FakeRecvConn()
        s = _FakeSendConn(r)
        return r, s

    def Process(self, target, args, daemon=False):
        return _FakeProcess(target, args, daemon=daemon)


def _fake_wait(conns, timeout=None):
    deadline = time.monotonic() + (timeout or 0.0)
    while True:
        ready = [c for c in conns if c._ready.is_set()]
        if ready:
            return ready
        if timeout is not None and time.monotonic() >= deadline:
            return []
        time.sleep(0.005)


class TestSpilloverWaves(unittest.TestCase):
    def test_disabled_or_no_spillover_gpus(self):
        self.assertEqual(inference._spillover_waves(300, 6, has_spillover_gpus=False), 1)
        with mock.patch.dict(os.environ, {"NOVA_BOLTZ_SPILLOVER": "0"}):
            self.assertEqual(inference._spillover_waves(300, 6, has_spillover_gpus=True), 1)

    def test_small_vs_large_molecule_counts(self):
        with mock.patch.dict(os.environ, {"NOVA_BOLTZ_SPILLOVER": "1"}, clear=False):
            os.environ.pop("NOVA_BOLTZ_SPILLOVER_WAVES", None)
            # Tiny epoch stays 1 wave (no extra model load overhead)
            self.assertEqual(inference._spillover_waves(25, 6, has_spillover_gpus=True), 1)
            # Medium epoch scales proportionally (150 // (6*5) = 5)
            self.assertEqual(inference._spillover_waves(150, 6, has_spillover_gpus=True), 5)
            # Heavy epoch caps at _DEFAULT_SPILLOVER_WAVES (8)
            self.assertEqual(inference._spillover_waves(300, 6, has_spillover_gpus=True), 8)

    def test_custom_wave_override(self):
        with mock.patch.dict(os.environ, {"NOVA_BOLTZ_SPILLOVER_WAVES": "3"}):
            self.assertEqual(inference._spillover_waves(300, 6, has_spillover_gpus=True), 3)


class TestDynamicSpilloverScheduling(unittest.TestCase):
    def test_gpu1_stays_locked_during_boltzgen_then_joins_boltz(self):
        events = []
        boltzgen_running = threading.Event()
        boltzgen_done = threading.Event()
        violations = []

        def fake_infer(gpu_id, payload, kind, shard_id, num_shards):
            t0 = time.monotonic()
            events.append(("start", kind, shard_id, gpu_id))
            if kind == "boltzgen":
                boltzgen_running.set()
                time.sleep(0.08)
                boltzgen_running.clear()
                boltzgen_done.set()
                return {
                    "gpu": gpu_id,
                    "ok": True,
                    "per_nanobody_components": {1: {"SEQ": {"P0": {"score": 1.0}}}},
                    "t_start": t0,
                    "t_end": time.monotonic(),
                }
            # Boltz worker: assert we NEVER run on GPU 1 while boltzgen is active
            if gpu_id == 1 and boltzgen_running.is_set():
                violations.append((shard_id, gpu_id))
            time.sleep(0.06)
            smi = f"C{'C' * shard_id}"
            return {
                "gpu": gpu_id,
                "ok": True,
                "shard_id": shard_id,
                "unique_molecules": {smi: [(1, shard_id)]},
                "per_molecule_components": {1: {smi: {"T0": {"final_score": 0.1}}}},
                "final_boltz_scores": {1: {"T0": {smi: 0.1}}},
                "t_start": t0,
                "t_end": time.monotonic(),
            }

        total_shards = 8
        specs = [(0, {}, "boltz", s, total_shards) for s in range(total_shards)]
        specs.append((1, {}, "boltzgen", 0, 1))

        with (
            mock.patch.object(inference, "infer_worker", side_effect=fake_infer),
            mock.patch.object(inference.mp_connection, "wait", side_effect=_fake_wait),
            mock.patch.object(inference, "_gpu_free_mib", return_value={0: 48000, 1: 48000}),
            mock.patch.object(inference, "_POLL_INTERVAL_S", 0.01),
        ):
            results = inference._run_workers(
                _FakeCtx(),
                specs,
                deadline_s=10.0,
                gpu_pools={"boltz": [0, 0], "boltzgen": [1]},
                max_retries=0,
                max_concurrent_by_gpu={0: 2},
                locked_gpus={1},
                spillover_gpus=[1],
            )

        self.assertEqual(violations, [], "Boltz must not touch GPU 1 while BoltzGen is active")
        boltz_res = [r for r in results if "final_boltz_scores" in r]
        self.assertEqual(len(boltz_res), total_shards)
        self.assertTrue(all(r["ok"] for r in results))
        boltz_gpus_used = {r["gpu"] for r in boltz_res}
        self.assertEqual(boltz_gpus_used, {0, 1}, "GPU 1 should execute queued Boltz shards after BoltzGen finishes")

        # Verify merged outputs contain all disjoint shards
        uniq, comps, scores = inference._merge_boltz_shards(boltz_res)
        self.assertEqual(len(uniq), total_shards)
        self.assertEqual(len(scores[1]["T0"]), total_shards)

    def test_vram_capped_spillover_gpu_does_not_oversubscribe(self):
        max_on_gpu1 = [0]
        cur_on_gpu1 = [0]
        lock = threading.Lock()

        def fake_infer(gpu_id, payload, kind, shard_id, num_shards):
            t0 = time.monotonic()
            if kind == "boltzgen":
                time.sleep(0.03)
                return {
                    "gpu": gpu_id,
                    "ok": True,
                    "per_nanobody_components": {},
                    "t_start": t0,
                    "t_end": time.monotonic(),
                }
            if gpu_id == 1:
                with lock:
                    cur_on_gpu1[0] += 1
                    max_on_gpu1[0] = max(max_on_gpu1[0], cur_on_gpu1[0])
            time.sleep(0.06)
            if gpu_id == 1:
                with lock:
                    cur_on_gpu1[0] -= 1
            return {
                "gpu": gpu_id,
                "ok": True,
                "shard_id": shard_id,
                "unique_molecules": {f"S{shard_id}": [(1, shard_id)]},
                "per_molecule_components": {1: {f"S{shard_id}": {"T0": {}}}},
                "final_boltz_scores": {1: {"T0": {f"S{shard_id}": 0.1}}},
                "t_start": t0,
                "t_end": time.monotonic(),
            }

        specs = [(0, {}, "boltz", s, 6) for s in range(6)] + [(1, {}, "boltzgen", 0, 1)]
        # GPU 1 only has 8000 MiB free -> with 6000 MiB/worker, at most 1 worker may run on GPU 1
        with (
            mock.patch.object(inference, "infer_worker", side_effect=fake_infer),
            mock.patch.object(inference.mp_connection, "wait", side_effect=_fake_wait),
            mock.patch.object(inference, "_gpu_free_mib", return_value={0: 48000, 1: 8000}),
            mock.patch.object(inference, "_worker_vram_mib", return_value=6000),
            mock.patch.object(inference, "_POLL_INTERVAL_S", 0.01),
        ):
            results = inference._run_workers(
                _FakeCtx(),
                specs,
                deadline_s=10.0,
                gpu_pools={"boltz": [0, 0], "boltzgen": [1]},
                max_retries=0,
                max_concurrent_by_gpu={0: 2},
                locked_gpus={1},
                spillover_gpus=[1],
            )

        self.assertEqual(len([r for r in results if r["ok"]]), 7)
        self.assertLessEqual(max_on_gpu1[0], 1, "Spillover GPU must respect VRAM headroom")

    def test_deadline_reports_both_running_and_queued_shards(self):
        def fake_slow_infer(gpu_id, payload, kind, shard_id, num_shards):
            time.sleep(2.0)
            return {"gpu": gpu_id, "ok": True, "shard_id": shard_id}

        specs = [(0, {}, "boltz", s, 4) for s in range(4)]
        with (
            mock.patch.object(inference, "infer_worker", side_effect=fake_slow_infer),
            mock.patch.object(inference.mp_connection, "wait", side_effect=_fake_wait),
            mock.patch.object(inference, "_POLL_INTERVAL_S", 0.02),
            mock.patch.object(inference, "_TEARDOWN_JOIN_S", 0.05),
        ):
            results = inference._run_workers(
                _FakeCtx(),
                specs,
                deadline_s=0.08,
                gpu_pools={"boltz": [0, 0]},
                max_retries=0,
                max_concurrent_by_gpu={0: 2},
                locked_gpus=set(),
                spillover_gpus=[],
            )

        self.assertEqual(len(results), 4)
        self.assertTrue(all(not r["ok"] for r in results))
        errs = [r["error"] for r in results]
        self.assertEqual(sum("timed out" in e for e in errs), 2)
        self.assertEqual(sum("never started" in e for e in errs), 2)

    def test_main_end_to_end_parity_between_spillover_on_and_off(self):
        # 3 UIDs x 20 distinct molecules = 60 unique SMILES; verify identical assembled scores
        valid_mols = {
            uid: {"smiles": [f"MOL_{uid}_{i}" for i in range(20)]}
            for uid in (1, 2, 3)
        }
        valid_nanos = {1: {"sequences": ["QVQLVESGGGLVQAGGSLRLSCAAS"]}}

        class _Cfg:
            epoch_length = 361

            def to_dict(self):
                return {
                    "epoch_length": 361,
                    "boltz_mode": "max",
                    "small_molecule_target": ["O15427"],
                }

        def run_case(spillover_env: str):
            score_dict = {uid: {} for uid in (1, 2, 3)}
            gpus_seen = set()

            def fake_infer(gpu_id, payload, kind, shard_id, num_shards):
                t0 = time.monotonic()
                if kind == "boltzgen":
                    time.sleep(0.03)
                    return {
                        "gpu": gpu_id,
                        "ok": True,
                        "per_nanobody_components": {1: {"QVQLVESGGGLVQAGGSLRLSCAAS": {"P0": {"score": 1.0}}}},
                        "t_start": t0,
                        "t_end": time.monotonic(),
                    }
                gpus_seen.add(gpu_id)
                time.sleep(0.02)
                all_smis = sorted({s for d in payload["molecules"].values() for s in d["smiles"]})
                mine = [s for idx, s in enumerate(all_smis) if idx % num_shards == shard_id]
                uniq, comps, finals = {}, {}, {}
                for s in mine:
                    uid = int(s.split("_")[1])
                    idx = int(s.split("_")[2])
                    val = round(0.10 + uid * 0.01 + idx * 0.001, 6)
                    uniq[s] = [(uid, idx)]
                    comps.setdefault(uid, {})[s] = {"O15427": {"final_score": val}}
                    finals.setdefault(uid, {}).setdefault("O15427", {})[s] = val
                return {
                    "gpu": gpu_id,
                    "ok": True,
                    "shard_id": shard_id,
                    "unique_molecules": uniq,
                    "per_molecule_components": comps,
                    "final_boltz_scores": finals,
                    "t_start": t0,
                    "t_end": time.monotonic(),
                }

            env = {
                "NOVA_BOLTZ_SHARDS": "2",
                "NOVA_BOLTZ_GPUS": "0,0",
                "NOVA_BOLTZGEN_GPUS": "1",
                "NOVA_BOLTZ_SPILLOVER": spillover_env,
                "NOVA_BOLTZ_SPILLOVER_WAVES": "4",
                "NOVA_INFERENCE_MAX_RETRIES": "0",
            }
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(inference.torch.cuda, "device_count", return_value=2),
                mock.patch.object(inference.mp, "get_context", return_value=_FakeCtx()),
                mock.patch.object(inference, "infer_worker", side_effect=fake_infer),
                mock.patch.object(inference.mp_connection, "wait", side_effect=_fake_wait),
                mock.patch.object(inference, "_gpu_free_mib", return_value={0: 48000, 1: 48000}),
                mock.patch.object(inference, "_POLL_INTERVAL_S", 0.01),
            ):
                res = inference.main(valid_mols, valid_nanos, score_dict, _Cfg())
            return res, score_dict, gpus_seen

        res_off, sd_off, gpus_off = run_case("0")
        res_on, sd_on, gpus_on = run_case("1")

        self.assertEqual(gpus_off, {0})
        self.assertEqual(gpus_on, {0, 1}, "Spillover should utilize freed GPU 1")
        self.assertEqual(sd_on, sd_off, "Spillover must produce identical molecule scores")
        self.assertEqual(len(res_on.boltz.unique_molecules), 60)
        self.assertEqual(res_on.boltz.per_molecule_components, res_off.boltz.per_molecule_components)

    def test_spillover_never_touches_unassigned_gpus_on_shared_host(self):
        valid_mols = {1: {"smiles": [f"M{i}" for i in range(40)]}}
        valid_nanos = {1: {"sequences": ["QVQLVESGGGLVQAGGSLRLSCAAS"]}}
        score_dict = {1: {}}
        gpus_seen = set()

        class _Cfg:
            epoch_length = 361

            def to_dict(self):
                return {"epoch_length": 361, "boltz_mode": "max", "small_molecule_target": ["O15427"]}

        def fake_infer(gpu_id, payload, kind, shard_id, num_shards):
            t0 = time.monotonic()
            gpus_seen.add(gpu_id)
            if kind == "boltzgen":
                time.sleep(0.02)
                return {"gpu": gpu_id, "ok": True, "per_nanobody_components": {}, "t_start": t0, "t_end": time.monotonic()}
            time.sleep(0.02)
            return {
                "gpu": gpu_id,
                "ok": True,
                "shard_id": shard_id,
                "unique_molecules": {f"M{shard_id}": [(1, shard_id)]},
                "per_molecule_components": {1: {f"M{shard_id}": {"O15427": {}}}},
                "final_boltz_scores": {1: {"O15427": {f"M{shard_id}": 0.1}}},
                "t_start": t0,
                "t_end": time.monotonic(),
            }

        env = {
            "NOVA_BOLTZ_SHARDS": "2",
            "NOVA_BOLTZ_GPUS": "0,0",
            "NOVA_BOLTZGEN_GPUS": "1",
            "NOVA_BOLTZ_SPILLOVER": "1",
            "NOVA_BOLTZ_SPILLOVER_WAVES": "4",
            "NOVA_INFERENCE_MAX_RETRIES": "0",
        }
        # Host has 4 GPUs, but validator is only assigned GPUs 0 and 1
        with (
            mock.patch.dict(os.environ, env, clear=False),
            mock.patch.object(inference.torch.cuda, "device_count", return_value=4),
            mock.patch.object(inference.mp, "get_context", return_value=_FakeCtx()),
            mock.patch.object(inference, "infer_worker", side_effect=fake_infer),
            mock.patch.object(inference.mp_connection, "wait", side_effect=_fake_wait),
            mock.patch.object(inference, "_gpu_free_mib", return_value={0: 48000, 1: 48000, 2: 48000, 3: 48000}),
            mock.patch.object(inference, "_POLL_INTERVAL_S", 0.01),
        ):
            inference.main(valid_mols, valid_nanos, score_dict, _Cfg())

        self.assertEqual(gpus_seen, {0, 1}, "Spillover must never claim GPUs outside NOVA_BOLTZ_GPUS / NOVA_BOLTZGEN_GPUS")


if __name__ == "__main__":
    unittest.main()
