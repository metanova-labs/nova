import zlib

import bittensor as bt
from bittensor_drand import encrypt_at_round


COMPOUND_CHANNEL = 0
QUICKNET_GENESIS = 1692803367
MAX_ANSWER_BYTES = 2048
MAX_CIPHERTEXT_BYTES = 1024
TRANSACTION_PERIOD = 16


def encode_answer(netuid, start_block, hotkey, molecules, sequences):
    answer = f"{netuid}:{COMPOUND_CHANNEL}:{start_block}:{hotkey}|{molecules or '~'}|{sequences or '~'}"
    raw = answer.encode("ascii")
    if len(raw) > MAX_ANSWER_BYTES:
        raise ValueError("Compound answer too large")
    return zlib.compress(raw)


def decode_answer(data, netuid, start_block, hotkey):
    if isinstance(data, str):
        data = bytes.fromhex(data.removeprefix("0x"))
    decoder = zlib.decompressobj()
    raw = decoder.decompress(bytes(data), MAX_ANSWER_BYTES + 1)
    if not decoder.eof or decoder.unused_data or len(raw) > MAX_ANSWER_BYTES:
        raise ValueError("Invalid compressed answer")

    header, molecules, sequences = raw.decode("ascii").split("|")
    if header != f"{netuid}:{COMPOUND_CHANNEL}:{start_block}:{hotkey}":
        raise ValueError("Wrong commitment owner or epoch")
    if not molecules or not sequences or any(c.isspace() for c in molecules + sequences):
        raise ValueError("Invalid Compound answer")

    return {
        "molecules": [] if molecules == "~" else molecules.split(","),
        "sequences": [] if sequences == "~" else sequences.split(","),
    }


async def submit_response(subtensor, wallet, config, start_block, end_block, molecules, sequences):
    hotkey = wallet.hotkey.ss58_address
    netuid = config.netuid
    if not 0 <= config.max_burn_rao < 2**64:
        raise ValueError("Invalid maximum commitment burn")
    if (not molecules or molecules == "~") and (not sequences or sequences == "~"):
        bt.logging.warning("No candidate molecules or nanobodies to submit")
        return

    uid = await subtensor.get_uid_for_hotkey_on_subnet(hotkey, netuid)
    if uid is None:
        raise ValueError(f"Hotkey is not registered on subnet {netuid}")
    last = await subtensor.substrate.query(
        "Commitments", "ChannelLastCommitment", [netuid, hotkey, COMPOUND_CHANNEL]
    )
    if last.value is not None and last.value >= start_block:
        bt.logging.info("Already submitted this epoch")
        return

    price = await subtensor.substrate.runtime_call(
        "SubnetRegistrationRuntimeApi", "get_commit_burn", [netuid, 0, COMPOUND_CHANNEL]
    )
    burn = price["burn"] if price else 0
    bt.logging.info(f"Current commitment burn: {burn} rao")
    if burn > config.max_burn_rao:
        raise ValueError("Channel burn exceeds --max-burn-rao")

    block = await subtensor.get_current_block()
    cutoff = end_block - config.no_submission_blocks
    if not start_block < block < cutoff - TRANSACTION_PERIOD:
        bt.logging.warning("Outside the submission window")
        return

    block_hash = await subtensor.determine_block_hash(block)
    timestamp = await subtensor.substrate.query("Timestamp", "Now", block_hash=block_hash)
    # Quicknet publishes every three seconds. Target the middle of the closing window.
    target_block = cutoff + config.no_submission_blocks // 2
    reveal_round = (timestamp.value // 1000 - QUICKNET_GENESIS) // 3 + 1 + 4 * (target_block - block)
    answer = encode_answer(netuid, start_block, hotkey, molecules, sequences)
    encrypted, reveal_round = encrypt_at_round(answer, reveal_round)
    if len(encrypted) > MAX_CIPHERTEXT_BYTES:
        raise ValueError("Encrypted answer exceeds the chain's 1024-byte field limit")

    field = {"TimelockEncrypted": {"encrypted": bytes(encrypted), "reveal_round": reveal_round}}
    call = await subtensor.substrate.compose_call(
        call_module="Commitments",
        call_function="set_commitment_to",
        call_params={
            "netuid": netuid,
            "mecid": 0,
            "channel": COMPOUND_CHANNEL,
            "hotkey": hotkey,
            "info": {"fields": [[field]]},
            "max_burn": config.max_burn_rao,
        },
    )
    bt.logging.info(f"Channel {COMPOUND_CHANNEL}: {len(encrypted)} encrypted bytes, reveal round {reveal_round}")

    wallet.unlock_coldkey()
    if await subtensor.get_current_block() >= cutoff - TRANSACTION_PERIOD:
        bt.logging.warning("Too close to cutoff to submit")
        return
    response = await subtensor.sign_and_send_extrinsic(
        call=call, wallet=wallet, sign_with="coldkey", period=TRANSACTION_PERIOD, wait_for_finalization=True
    )
    if not response.success:
        raise RuntimeError(f"Commitment failed: {response.message}")
    bt.logging.info("Commitment finalized")
