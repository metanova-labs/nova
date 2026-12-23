import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from bittensor_drand import decrypt_with_signature

from neurons.commitments import QUICKNET_GENESIS, decode_answer, encode_answer, submit_response
from neurons.validator.commitments import gather_commitments
from neurons.validator.ranking import rank_uids


class TestCommitments(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = SimpleNamespace(netuid=68, no_submission_blocks=10, max_burn_rao=0)
        self.wallet = Mock()
        self.wallet.hotkey.ss58_address = "alice"
        self.st = AsyncMock()
        self.st.get_uid_for_hotkey_on_subnet.return_value = 0
        self.st.get_current_block.return_value = 400
        self.st.determine_block_hash.return_value = "boundary"
        self.st.substrate.runtime_call.return_value = None
        self.st.substrate.query.return_value = SimpleNamespace(value=None)
        self.st.sign_and_send_extrinsic.return_value = SimpleNamespace(success=True)

    async def submit(self):
        return await submit_response(self.st, self.wallet, self.config, 361, 722, "a,b", "c")

    async def test_native_round_trip(self):
        # Published Quicknet pulse for round 35026523.
        signature = (
            "8a081cf673bb699580cb538a5d439eec58330640775bd2ee"
            "743f14520c1e1993460d28c4dfaff89c9cbb9680fffe734a"
        )
        timestamp = (QUICKNET_GENESIS + (35026523 - 1) * 3 - (717 - 400) * 12) * 1000
        self.st.substrate.query.side_effect = [SimpleNamespace(value=None), SimpleNamespace(value=timestamp)]
        self.config.max_burn_rao = 123
        self.st.substrate.runtime_call.return_value = {"burn": 123}
        await self.submit()
        self.st.substrate.runtime_call.assert_awaited_once_with(
            "SubnetRegistrationRuntimeApi", "get_commit_burn", [68, 0, 0]
        )
        call = self.st.substrate.compose_call.await_args.kwargs
        self.assertEqual(call["call_function"], "set_commitment_to")
        params = call["call_params"]
        self.assertEqual((params["netuid"], params["mecid"], params["channel"]), (68, 0, 0))
        self.assertEqual(params["max_burn"], 123)
        self.assertEqual(self.st.sign_and_send_extrinsic.await_args.kwargs["sign_with"], "coldkey")
        field = params["info"]["fields"][0][0]["TimelockEncrypted"]
        self.assertEqual(field["reveal_round"], 35026523)
        data = decrypt_with_signature(field["encrypted"], signature)
        self.assertEqual(zlib.decompress(data), b"68:0:361:alice|a,b|c")
        self.assertEqual(decode_answer(data, 68, 361, "alice"), {
            "molecules": ["a", "b"], "sequences": ["c"]
        })

    async def test_cutoff_before_signing(self):
        self.st.get_current_block.side_effect = [400, 696]
        self.st.substrate.query.side_effect = [SimpleNamespace(value=None), SimpleNamespace(value=1797882756000)]
        await self.submit()
        self.st.substrate.compose_call.assert_awaited_once()
        self.wallet.unlock_coldkey.assert_called_once()
        self.st.sign_and_send_extrinsic.assert_not_awaited()

    async def test_unregistered(self):
        self.st.get_uid_for_hotkey_on_subnet.return_value = None
        with self.assertRaises(ValueError):
            await self.submit()
        self.wallet.unlock_coldkey.assert_not_called()
        self.st.sign_and_send_extrinsic.assert_not_awaited()

    async def test_burn_limit(self):
        self.st.substrate.runtime_call.return_value = {"burn": 1}
        with self.assertRaises(ValueError):
            await self.submit()
        self.wallet.unlock_coldkey.assert_not_called()
        self.st.sign_and_send_extrinsic.assert_not_awaited()

    async def test_restart_and_cutoff(self):
        self.st.substrate.query.return_value = SimpleNamespace(value=370)
        await self.submit()
        self.wallet.unlock_coldkey.assert_not_called()
        self.st.substrate.query.return_value = SimpleNamespace(value=None)
        self.st.get_current_block.return_value = 712
        await self.submit()
        self.st.sign_and_send_extrinsic.assert_not_awaited()

    async def test_epoch_snapshot(self):
        writes = [362, 711, 361, 712, 711, 711, 711, 711, 711, 711, None]
        hotkeys = [str(i) for i in range(len(writes))]

        def answer(key):
            return "0x" + encode_answer(68, 361, key, "a,b", "~").hex()

        histories = {
            "0": [(answer("0"), 350), (answer("0"), 712)],
            "1": [(answer("1"), 722)],
            "4": [(answer("4"), 711)],
            "5": [(answer("0"), 720)],
            "6": [("0x1234", 720)],
            "7": None,
            "8": [(answer("8"), 720), (answer("8"), 721)],
            "9": [(answer("9"), 723)],
        }

        async def query(module, name, params, block_hash):
            self.assertEqual((module, block_hash), ("Commitments", "boundary"))
            netuid, hotkey, channel = params
            self.assertEqual((netuid, channel), (68, 0))
            if name == "ChannelLastCommitment":
                return SimpleNamespace(value=writes[int(hotkey)])
            self.assertEqual(name, "ChannelRevealedCommitments")
            return SimpleNamespace(value=histories[hotkey])

        self.st.substrate.query.side_effect = query
        chain = SimpleNamespace(call=lambda fn, **kwargs: fn(self.st))
        entries = await gather_commitments(chain, SimpleNamespace(hotkeys=hotkeys), 361, 722, self.config)
        self.assertEqual(list(entries), [0, 1])
        self.assertEqual(entries[1], {
            "molecules": ["a", "b"], "sequences": [], "block_submitted": 711, "hotkey": "1"
        })
        self.st.determine_block_hash.assert_awaited_once_with(722)

    def test_wrong_context_or_invalid_data(self):
        data = encode_answer(68, 361, "alice", "~", "b")
        self.assertEqual(decode_answer(data, 68, 361, "alice")["sequences"], ["b"])
        for args in [(68, 722, "alice"), (69, 361, "alice"), (68, 361, "bob")]:
            with self.assertRaises(ValueError):
                decode_answer(data, *args)
        for raw in [data[:-1], data + data, zlib.compress(b"x" * 10000)]:
            with self.assertRaises(ValueError):
                decode_answer(raw, 68, 361, "alice")

    def test_only_native_compound_answers(self):
        for raw in [b"a,b|c", b"68:1:361:alice|a,b|c", b"68:2:361:alice|a,b|c"]:
            with self.assertRaises(ValueError):
                decode_answer(zlib.compress(raw), 68, 361, "alice")

    def test_block_then_uid(self):
        scores = {uid: {"final_molecule_score": 1, "block_submitted": block}
                  for uid, block in [(3, 388), (2, 388), (1, 390)]}
        self.assertEqual(rank_uids(scores, {}, "molecule"), {2: 1, 3: 2, 1: 3})
