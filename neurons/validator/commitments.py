import asyncio
import zlib

import bittensor as bt

from neurons.commitments import COMPOUND_CHANNEL, decode_answer


async def gather_commitments(chain, metagraph, start_block, end_block, config):
    block_hash = await chain.call(lambda st: st.determine_block_hash(end_block))
    cutoff = end_block - config.no_submission_blocks
    netuid = config.netuid

    async def query(st, name, hotkeys):
        return await asyncio.gather(*[
            st.substrate.query(
                "Commitments", name, [netuid, hotkey, COMPOUND_CHANNEL], block_hash=block_hash
            ) for hotkey in hotkeys
        ])

    writes = await chain.call(
        lambda st: query(st, "ChannelLastCommitment", metagraph.hotkeys), timeout_s=30
    )
    eligible = {
        uid: metagraph.hotkeys[uid] for uid, write in enumerate(writes)
        if write.value is not None and start_block < write.value < cutoff
    }
    reveals = await chain.call(
        lambda st: query(st, "ChannelRevealedCommitments", eligible.values()), timeout_s=30
    )

    uid_to_data = {}
    for (uid, hotkey), history in zip(eligible.items(), reveals):
        answers = [data for data, block in history.value or [] if cutoff <= block <= end_block]
        if len(answers) != 1:
            bt.logging.warning(f"UID {uid}: expected one reveal, got {len(answers)}")
            continue
        try:
            answer = decode_answer(answers[0], netuid, start_block, hotkey)
        except (ValueError, TypeError, zlib.error) as e:
            bt.logging.warning(f"UID {uid}: invalid commitment: {e}")
            continue
        uid_to_data[uid] = {
            **answer,
            "block_submitted": writes[uid].value,
            "hotkey": hotkey,
        }

    bt.logging.info(f"Channel {COMPOUND_CHANNEL}: {len(eligible)} commitments, {len(uid_to_data)} revealed")
    return uid_to_data
