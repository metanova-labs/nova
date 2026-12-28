# Validator Documentation

## Overview

Validators are a core component of the NOVA subnet that evaluate miner submissions, score them using machine learning models, and set weights on the Bittensor network. Validators process molecular (SMILES) and nanobody (protein sequence) submissions from miners each epoch, validate them, score them against target proteins, and determine winners.

## Architecture

The validator operates in an epoch-based cycle:

1. **Commitment Gathering**: Reads the last write block for each registered hotkey
2. **Reveal**: Reads the chain’s time-lock reveals at the epoch boundary
3. **Validation**: Validates molecules and nanobodies according to chemical/biological rules
4. **Scoring**: Uses ML models (Boltz and Boltzgen) to score submissions against target proteins
5. **Ranking**: Calculates final scores and determines winners
6. **Weight Setting**: Sets weights on the Bittensor network to reward winners

## Key Components

### Core Modules

#### `validator.py`
Main entry point and orchestration logic. Contains:
- `main()`: Main validator loop that waits for epoch boundaries
- `process_epoch()`: Processes a complete epoch end-to-end
- Handles epoch timing, metagraph updates, and weight setting

#### `setup.py`
Configuration and initialization:
- `get_config()`: Parses command-line arguments and loads configuration
- `setup_logging()`: Configures Bittensor logging to file
- `check_registration()`: Verifies validator is registered on subnet

#### `commitments.py`
- `gather_commitments()` reads channel 0 at the epoch boundary.
- `neurons.commitments.decode_answer()` verifies the owner and epoch before parsing the answer.

#### `molecule_validity.py`
Validates molecular submissions:
- `validate_molecules_and_calculate_entropy()`: Validates SMILES strings
- Checks for:
  - Valid SMILES format
  - Duplicate molecules
  - Reaction compatibility (if filtering enabled)
  - Chemical validity (RDKit parsing)
  - Fingerprint entropy calculation

#### `nanobody_validity.py`
Validates nanobody (protein sequence) submissions:
- `validate_nanobodies()`: Validates protein sequences
- Checks for:
  - Valid amino acid composition
  - Sequence length constraints
  - Homopolymer runs
  - Di-repeat pairs
  - Signal peptide patterns
  - Duplicate sequences, including similarity to archived top sequences
  - Human germline identity, the epoch's allowed V gene, and VHH hallmarks
  - Canonical IMGT cysteines (H23 and H104) and the epoch's allowed CDR3 length
  - Developability, surface hydrophobic patches, and Aggrescan3D

#### `ranking.py`
Score calculation and winner determination:
- `calculate_scores_for_type()`: Aggregates scores for molecules or nanobodies
- `determine_winner()`: Determines winning UID based on final scores
- Handles tie-breaking using the original submission block and UID

#### `weights.py`
Weight setting on Bittensor network:
- `set_weights()`: Sets weights on-chain with retry logic
- Implements burn rate (73.7% to UID 0)
- Distributes remaining weights to winners

#### `monitoring.py`
Validator monitoring and reporting:
- `monitor_validator()`: Sends monitoring data to external service
- Tracks validator performance, scores, and machine info

#### `score_sharing.py`
External score sharing functionality:
- `apply_external_scores()`: Applies scores from external API
- Enables cross-validator score validation

#### `save_data.py`
Data submission to dashboard:
- `submit_epoch_results()`: Submits epoch results to dashboard API
- Includes scores, submissions, and metadata

## Configuration

### Environment Variables

Required in `.env` file:

```bash
# Network configuration
SUBTENSOR_NETWORK="wss://entrypoint-finney.opentensor.ai:443"  # or your local node

# Validator API key (for monitoring and score sharing, not needed in test_mode)
VALIDATOR_API_KEY="your_api_key"

# Score sharing API (averages out results of non-deterministic models)
SCORE_SHARE_API_URL="https://vali-score-share-api.metanova-labs.ai"

# Auto-updater (optional)
AUTO_UPDATE=1  # Enable automatic updates
```

### Command-Line Arguments

```bash
python3 neurons/validator/validator.py \
  --wallet.name <wallet_name> \
  --wallet.hotkey <hotkey_name> \
  --test_mode \                    # Optional: run without setting weights
  --local_input_file <path> \      # Optional: use a local file with --test_mode
  --logging.debug                  # Logging level (debug recommended)
```

### Configuration Options

The validator loads configuration from `config/config_loader.py` which includes:
- `num_molecules`: Number of molecules per submission
- `num_sequences`: Number of nanobody sequences per submission
- `boltz_mode`: Ranking mode for molecules ('max' or 'min')
- `boltzgen_rank_mode`: Ranking mode for nanobodies ('max' or 'min')
- `epoch_length`: Blocks per epoch (auto-detected from chain)
- `min_sequence_length`: Minimum nanobody sequence length
- `max_sequence_length`: Maximum nanobody sequence length
- `max_homopolymer_run`: Maximum consecutive identical amino acids
- And more (see nova/config/config.yaml for all configurable values)

For each model, there is also a specific config file that stores configurable values that are only relevant for that model. 

## Running a Validator

### Prerequisites (production)

1. **Registration**: Validator must be registered on subnet 68
2. **Stake**: Minimum 1000 NOVA stake required
3. **Hardware**: Sufficient GPU and RAM for ML model operations. In production, 2 GPUs are required to process all submissions within an epoch (molecules and nanobodies are evaluated in parallel). If a single GPU is provided, molecules and nanobodies will be evaluated sequentially.
4. **Network**: Stable connection to Bittensor network
5. **System**: 
- Ubuntu 24.04 LTS (recommended)
- Python 3.12
- CUDA 12.6 (recommended)

For test_mode, registration and stake checks are skipped.

### Basic Usage

Installation:
```bash
./install_deps_cu126.sh
```

Running:
```bash
# Activate virtual environment
source .venv/bin/activate

# Run validator
python3 neurons/validator/validator.py \
  --wallet.name my_wallet \
  --wallet.hotkey my_hotkey \
  --logging.info
```

### Test Mode

Run validator without setting weights (useful for testing):

```bash
python3 neurons/validator/validator.py \
  --wallet.name my_wallet \
  --wallet.hotkey my_hotkey \
  --test_mode
```

### Local Input Mode

Test with local input file instead of fetching from chain:

```bash
python3 neurons/validator/validator.py \
  --wallet.name my_wallet \
  --wallet.hotkey my_hotkey \
  --local_input_file /path/to/input \
  --test_mode
```

Local input format:
```
  uid1|mol1,mol2...|seq1,seq2...
  uid2|mol3,mol4...|seq3,seq4...
  ...
```

### Accepted input formats:

The input string submitted should follow the format `mol|seq`, using the | character as a separator. If multiple molecules or sequences are required, they should be comma separated.

Note: the character ~ is a null placeholder. It is accepted in miner submissions if they do not wish to participate in either molecules or nanobodies competition.

Examples:
```
  mol|seq   ✅
  ~|seq     ✅
  mol|~     ✅
  ~|~       Not sure why you would do that, but technically ✅

  mol       ❌
  seq       ❌
  mol|      ❌
  |seq      ❌
  seq|mol   ❌  # order must be mol|seq
  mol,seq   ❌  # separator must be `|`
```

## Epoch Processing Flow

### 1. Epoch Detection
- Validator waits for epoch boundary (block % epoch_length == 0)
- Calculates start and end blocks for current epoch

### 2. Challenge Parameters
- Derives challenge parameters from the epoch start block hash via `get_challenge_params_from_blockhash()`:
  - Targets, from config
  - Allowed reactions, when reaction filtering is enabled. With `rxn_group_filtering`, one id is drawn from each `rxn_groups` entry (`seed % len(group)`). Otherwise one id is drawn as `seed % total_reactions`.
  - Allowed V gene, when `v_neighborhood_categories` is set: one category, then one gene from that category
  - Allowed CDR3 length, when `cdr3_length_range` is set: one length from the inclusive range, drawn after the V gene
  - `allowed_v` and `allowed_cdr3_length` are passed into `validate_nanobodies()`

### 3. Commitment Gathering
- At the epoch boundary, read `ChannelLastCommitment` for mechanism 0, channel 0 using the metagraph at that block.
- For the current 361-block schedule, accepted write offsets are 1 through 350. A later write replaces the previous entry.

### 4. Reveal
- Read `ChannelRevealedCommitments` at the same block hash. Require exactly one reveal at offsets 351 through 361 inclusive.
- Verify the subnet, channel, epoch start block and hotkey in the decompressed answer. Skip missing, ambiguous or malformed answers.
- Use the original write block for ranking. The chain handles decryption.

### 5. Validation
- **Molecules**: Validates SMILES, checks duplicates, reaction compatibility, minimum required entropy if num_molecules > 1.
- **Nanobodies**: Validates sequences, then germline and VHH numbering, the epoch V gene and CDR3 length, and developability

### 6. Scoring
- Runs ML models (Boltz for molecules, Boltzgen for nanobodies)
- Scores each valid submission against the target proteins
- Aggregates scores across multiple targets, if applicable.

### 7. Ranking
- Calculates final scores for each UID
- Determines winners based on scoring mode (max/min)
- Tie-breaking: earliest block submission, then UID

### 8. Weight Setting
- Sets weights on-chain:
  - 73.7% to UID 0 (burn)
  - Remaining to winner(s)
- Retries up to 10 times with 12-second delays

### 9. Monitoring
- Sends monitoring data to external service
- Tracks validator performance and scores

## Scoring System

### Molecule Scoring (Boltz)
- Scores molecules against small molecule target proteins
- Supports multiple targets per epoch
- Final score: `config['boltz_metric']` items combined with `config['combination_strategy']`
- Mode: `max` (higher is better) or `min` (lower is better)

### Nanobody Scoring (Boltzgen)
- Also supports multiple targets per epoch
- Scores nanobody sequences against target proteins
- Ranks each miner's submission on each one of the selected metrics
- Final score: sum of each miner's rank across all metrics
- Mode: typically `min` (ranking higher is better)

### Score Aggregation
1. For each target, calculate average score across all valid items, if applicable
2. Sum averages across all targets to get final score
3. Invalid/missing items get `-inf` (max mode) or `inf` (min mode)

### Score sharing
All validators running share the scores they obtained via a dedicated API. This is done to increase robustness of scoring with nondeterinistic models. When all validators have finished the scoring loop, they retrieve scores of the remaining validators and set weights to the best average score accross all runs.

## Validation Rules

### Molecules
- Must be valid SMILES strings (parsable by RDKit)
- No duplicates within submission
- Must use one of the epoch’s allowed reaction ids when `random_valid_reaction` is enabled (one id from each `rxn_groups` entry, or a single id when group filtering is off). When that flag is off, the id must be in `allowed_reactions`.
- Must have valid chemical structure

### Nanobodies
- Must contain only valid amino acids (ACDEFGHIKLMNPQRSTVWY)
- Length between `min_sequence_length` and `max_sequence_length`
- No homopolymer runs exceeding `max_homopolymer_run`
- No di-repeat pairs exceeding `max_di_repeat_pairs`
- No signal peptide patterns
- No duplicate sequences, and no duplicate of an archived top sequence for the target (whole-sequence identity ≥ 0.95, CDR3 identity ≥ 0.85, or CDR3 ≥ 0.80 with CDR1 and CDR2 both ≥ 0.90)
- Human V and J identity at or above `min_human_v_identity` and `min_human_j_identity`; at least one sequence must carry the epoch's `allowed_v`
- IMGT VHH, with hallmark residues when `enforce_vhh_hallmarks` is set; H23 and H104 must be cysteine
- Every CDR3 length must equal the epoch's `allowed_cdr3_length`
- Developability profile must have no red flags; surface hydrophobic patches must be at or below `psh_strict_rejection_threshold`; Aggrescan3D must pass

## Logging

Logs are written to `bittensor.log` in the validator directory. Log levels:
- `--logging.debug`: Detailed debugging information (recommended)
- `--logging.info`: Standard operational information
- `--logging.warning`: Warnings only
- `--logging.error`: Errors only

## Monitoring

Validators can send monitoring data to external services:
- Machine information (GPU, CUDA version, etc.)
- Score distributions
- Winning UIDs and scores
- Epoch statistics

Set `VALIDATOR_API_KEY` environment variable to enable.

## Auto-Updater

Validators can automatically update from GitHub:
- Set `AUTO_UPDATE=1` in environment
- Checks for updates every configured interval
- Automatically pulls and restarts on updates


## Contributing

When modifying validator code:
1. Test changes in test mode first
2. Verify the native commitment round trip
3. Update documentation for new features
4. Follow existing code style and patterns
5. Add appropriate error handling

## Support

For issues or questions:
- Open an issue in the repository
- Contact the NOVA team
- Check logs in `bittensor.log` for detailed error information
