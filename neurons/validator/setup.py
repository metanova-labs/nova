import argparse
import os
import sys
from dotenv import load_dotenv
import bittensor as bt
from substrateinterface import SubstrateInterface

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(BASE_DIR)

from config.config_loader import load_config

def get_config():
    """
    Parse command-line arguments to set up the configuration for the wallet
    and subtensor client.
    """
    load_dotenv()
    parser = argparse.ArgumentParser('Nova')
    bt.Wallet.add_args(parser)
    bt.Subtensor.add_args(parser)
    
    parser.add_argument('--test_mode', action='store_true', 
                       help='Run test validator without setting weights')
    parser.add_argument('--local_input_file', type=str, default=None, 
                       help='Local input file for test mode')
    parser.add_argument('--remote_weights', action='store_true', 
                       help='Use remote wallet instead of local wallet. Only possible when emission override is enabled in config and an external process is setting weights.')

    bt.logging.add_args(parser)
    config = bt.Config(parser)
    if config.test_mode is None:
        parser.error("Set BT_NO_PARSE_CLI_ARGS=false to enable validator arguments")
    if config.local_input_file and not config.test_mode:
        parser.error("--local_input_file requires --test_mode")
    config.netuid = 68
    config.network = os.environ.get("SUBTENSOR_NETWORK")
    node = SubstrateInterface(url=config.network)
    try:
        config.epoch_length = node.query("SubtensorModule", "Tempo", [config.netuid]).value + 1
    finally:
        node.close()

    # Load configuration options
    config.update(load_config())

    return config

def setup_logging(config):
    """
    Configures Bittensor logging to write logs to a file named `validator.log` 
    in the same directory as this Python file
    """
    script_dir = os.path.dirname(os.path.abspath(__file__))
    bt.logging(config=config, logging_dir=script_dir, record_log=True)

    bt.logging.info(f"Running validator for subnet: {config.netuid} on network: {config.subtensor.network} with config:")
    bt.logging.info(config)

async def check_registration(wallet, chain, netuid):
    """
    Confirm that the wallet hotkey is in the metagraph for the specified netuid.
    Logs an error and exits if it's not registered. Warns if stake is less than 1000.
    """
    metagraph = await chain.call(lambda st: st.metagraph(netuid=netuid), timeout_s=30)
    my_hotkey_ss58 = wallet.hotkey.ss58_address

    if my_hotkey_ss58 not in metagraph.hotkeys:
        bt.logging.error(f"Hotkey {my_hotkey_ss58} is not registered on netuid {netuid}.")
        bt.logging.error("Are you sure you've registered and staked?")
        sys.exit(1) 
    
    uid = metagraph.hotkeys.index(my_hotkey_ss58)
    myStake = metagraph.S[uid]
    bt.logging.info(f"Hotkey {my_hotkey_ss58} found with UID={uid} and stake={myStake}")

    if (myStake < 1000):
        bt.logging.warning(f"Hotkey has less than 1000 stake, unable to validate")
