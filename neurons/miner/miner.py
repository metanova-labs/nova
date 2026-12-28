import os
import sys
import random
import argparse
import asyncio
from typing import Optional, Tuple

from dotenv import load_dotenv
import bittensor as bt

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(BASE_DIR)

from config.config_loader import load_config
from utils.constants import ALLOWED_AAS
from utils import get_challenge_params_from_blockhash
from neurons.commitments import TRANSACTION_PERIOD, submit_response
from combinatorial_db.reactions import get_random_reaction_product

'''
This example miner contains all logic necessary for submitting a response to the chain
in a format that will be accepted by the validator.

Each miner should implement their own logic for selecting candidate molecules and nanobodies.
The placeholder selection logic here is a random selection of a small molecule from the combinatorial db 
and a random mutation of a base nanobody sequence (therefore not competitive).
'''

# ----------------------------------------------------------------------------
# 1. CONFIG & ARGUMENT PARSING
# ----------------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:
    """
    Parses command line arguments and merges with config defaults.

    Returns:
        argparse.Namespace: The combined configuration object.
    """
    parser = argparse.ArgumentParser()
    # Add override arguments for network.
    parser.add_argument('--network', default=os.getenv('SUBTENSOR_NETWORK'), help='Network to use')
    # Adds override arguments for netuid.
    parser.add_argument('--netuid', type=int, default=379, help="The chain subnet uid.") #68 for mainnet
    parser.add_argument('--max-burn-rao', type=int, default=0, help="Maximum commitment burn per write in rao")
    bt.Subtensor.add_args(parser)
    bt.logging.add_args(parser)
    bt.Wallet.add_args(parser)

    # Parse combined config
    config = bt.Config(parser, strict=True)
    if config.max_burn_rao is None:
        parser.error("Set BT_NO_PARSE_CLI_ARGS=false to enable miner arguments")

    # Load protein selection params
    config.update(load_config())

    # Final logging dir
    config.full_path = os.path.expanduser(
        "{}/{}/{}/netuid{}/{}".format(
            config.logging.logging_dir,
            config.wallet.name,
            config.wallet.hotkey,
            config.netuid,
            'miner',
        )
    )

    # Ensure the logging directory exists.
    os.makedirs(config.full_path, exist_ok=True)
    return config


# ----------------------------------------------------------------------------
# 2. LOGGING SETUP
# ----------------------------------------------------------------------------

def setup_logging(config: argparse.Namespace) -> None:
    """
    Sets up Bittensor logging.

    Args:
        config (argparse.Namespace): The miner configuration object.
    """
    bt.logging(config=config, logging_dir=config.full_path)
    bt.logging.info(f"Running miner for subnet: {config.netuid} on network: {config.network} with config:")
    bt.logging.info(config)


# ----------------------------------------------------------------------------
# 3. ADD YOUR OWN CODE FOR MINING
# ----------------------------------------------------------------------------

def get_random_small_molecule(
    rng: Optional[random.Random] = None,
) -> Optional[str]:
    """
    Uses combinatorial_db.reactions to pick a random reaction and valid
    reactant IDs, then returns the product name in the format
    'rxn:rxn_id:mol1_id:mol2_id' or 'rxn:rxn_id:mol1_id:mol2_id:mol3_id'.
    Returns None if the DB is missing or no valid combination is found.
    """
    return get_random_reaction_product(rng=rng)


def mutate_sequence(
    sequence: str,
    num_mutations: int,
    rng: Optional[random.Random] = None,
) -> str:
    """
    Mutates a variable number of positions in a sequence by replacing residues
    with one of the allowed amino acids from utils.constants.ALLOWED_AAS.

    Args:
        sequence: The base amino acid sequence (e.g. nanobody one-letter codes).
        num_mutations: Number of positions to mutate. Clamped to [0, len(sequence)].
        rng: Optional random.Random instance for reproducible randomness.

    Returns:
        A new string with exactly num_mutations positions changed to random
        allowed AAs (always to a different residue at each chosen position).
    """
    if not sequence or num_mutations <= 0:
        return sequence
    rng = rng or random
    allowed = list(ALLOWED_AAS)
    seq_list = list(sequence)
    length = len(seq_list)
    num_mutations = min(num_mutations, length)
    indices = rng.sample(range(length), num_mutations)
    for i in indices:
        current = seq_list[i]
        choices = [a for a in allowed if a != current]
        if not choices:
            continue
        seq_list[i] = rng.choice(choices)
    return "".join(seq_list)


def dummy_get_candidate_products() -> Tuple[str, str]:
    """
    Returns a dummy candidate small molecule and nanobody.
    If n>1, items should be separated by ',' e.g. 'rxn:3:49485:2099:70633,rxn:3:49485:2099:70634'
    """
    try:
        candidate_small_molecules = get_random_small_molecule() #'rxn:3:49485:2099:70633'
    except Exception as e:
        bt.logging.error(f"Error getting candidate small molecule: {e}")
        candidate_small_molecules = "~"

    try:
        base_nanobody = 'EVELLASGGDLVQPGGSLRLSCAASGFTFSTYAMSWVRQAPGKGLERVSRVNQNGGTTTYADAMKGRFTISRDNAKNTLYLQMINVKPEDTAIYYCARWDGGSWSTDPWGRGTLVTVS'
        candidate_nanobodies = mutate_sequence(base_nanobody, num_mutations=random.randint(1, 30))
    except Exception as e:
        bt.logging.error(f"Error getting candidate nanobody: {e}")
        candidate_nanobodies = "~"
    
    return candidate_small_molecules, candidate_nanobodies

# ----------------------------------------------------------------------------
# 4. MAIN MINER LOOP
# ----------------------------------------------------------------------------

async def run_miner(config: argparse.Namespace) -> None:
    wallet = bt.Wallet(config=config)
    async with bt.AsyncSubtensor(network=config.network) as subtensor:
        epoch_length = await subtensor.tempo(config.netuid) + 1
        while True:
            block = await subtensor.get_current_block()
            start_block = block - block % epoch_length
            end_block = start_block + epoch_length
            if block == start_block:
                if not await subtensor.wait_for_block(start_block + 1):
                    raise RuntimeError("Lost connection at the epoch boundary")

            if end_block - block > config.no_submission_blocks + TRANSACTION_PERIOD:
                block_hash = await subtensor.determine_block_hash(start_block)
                challenge_params = get_challenge_params_from_blockhash(config, block_hash)
                bt.logging.info(f"Challenge params: {challenge_params}")
                molecules, nanobodies = dummy_get_candidate_products()
                await submit_response(
                    subtensor, wallet, config, start_block, end_block, molecules, nanobodies
                )
            else:
                bt.logging.info("Too close to cutoff to submit this epoch")

            if not await subtensor.wait_for_block(end_block + 1):
                raise RuntimeError("Lost connection while waiting for the next epoch")


# ----------------------------------------------------------------------------
# 5. ENTRY POINT
# ----------------------------------------------------------------------------

async def main() -> None:
    """
    Main entry point for asynchronous execution of the miner logic.
    """
    config = parse_arguments()
    setup_logging(config)
    await run_miner(config)


if __name__ == "__main__":
    load_dotenv()
    asyncio.run(main())
