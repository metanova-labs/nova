# NOVA - SN68

## High-throughput ML-driven drug screening.

### Accelerating drug discovery, powered by Bittensor.

NOVA harnesses global compute and collective intelligence to navigate huge unexplored chemical spaces, uncovering breakthrough compounds at a fraction of the cost and time.

## System Requirements

- Ubuntu 24.04 LTS (recommended)
- Python 3.10 - 3.12
- CUDA 12.6 (for GPU support)
- Sufficient RAM for ML model operations
- 2 GPU devices with > 48 GB VRAM for parallel inference. If only one is available, inference will run sequentially which may result in delayed/missing scoring rounds.
- Internet connection for network participation

## Installation and Running

1. Clone the repository:
```bash
git clone --recurse-submodules https://github.com/metanova-labs/nova.git
cd nova
```

2. Prepare your .env file as in example.env:
```
# General configs
SUBTENSOR_NETWORK="wss://entrypoint-finney.opentensor.ai:443" # or your chosen node
BT_NO_PARSE_CLI_ARGS=false # false to enable parsing of CLI args

# Parallel inference settings:
# The values are illustrative, but should work for most machines 
# you can use tools/calibrate_perf.py to get the most optimal values for you specific environment
NOVA_BOLTZ_SHARDS=6
NOVA_BOLTZ_GPUS=0,0,0,0,0,0
NOVA_BOLTZGEN_GPUS=1
NOVA_BOLTZ_THREADS=1
NOVA_MAX_CONCURRENT_TNP=8

# For validators
VALIDATOR_API_KEY="your_api_key"
AUTO_UPDATE="0" # Set to "1" to follow main
```

3. Install dependencies:
   ```bash
   ./install_deps.sh [--cuda <version>] && source "$HOME/.local/bin/env"  #cuda version is optional, default is 12.6
   export PATH="$HOME/.local/bin:$PATH"
   ```

4. Run:
```bash
# Activate your virtual environment:
source .venv/bin/activate

# Run your script:
# Miner submits on mainnet each epoch and pays transaction fees.
python3 neurons/miner/miner.py --netuid 68 --wallet.name <your_wallet> --wallet.hotkey <your_hotkey> --logging.info

# validator:
python3 neurons/validator/validator.py --wallet.name <your_wallet> --wallet.hotkey <your_hotkey> --logging.debug
```

## Configuration

The project uses several configuration files:
- `.env`: Environment variables and API keys
- `requirements/`: Dependency specifications for different environments
- Command-line arguments for runtime configuration

### Compound commitments

The miner submits one time-locked answer for molecules and nanobodies on mechanism 0, channel 0.
The registered hotkey's coldkey signs the transaction. Keep signing keys off untrusted machines.

The example miner submits placeholder candidates once per epoch. Each successful write, including a replacement,
costs the channel's current burn plus the network fee. `--max-burn-rao` defaults to 0 and
limits the burn per write, excluding network fees. The miner leaves 16 blocks for inclusion.

The validator reads the last write and the chain's revealed answer at the epoch boundary.
The write must be after the start block and before the final ten blocks. The answer must
be revealed in the closing window by the boundary. Ties use the submission block, then UID.
A late replacement invalidates that hotkey's entry.

## For Validators

DM the NOVA team to obtain an API key.


## Support

For support, please open an issue in the repository or contact the NOVA team.
