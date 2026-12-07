import os
from pathlib import Path
import re
import threading
import time
import requests
import bittensor as bt
from datasets import load_dataset

_UNIPROT_URL = "https://rest.uniprot.org/uniprotkb/{protein_code}.fasta"
_DEFAULT_CACHE_DIR = Path.home() / ".cache" / "nova" / "proteins"
_DEFAULT_TIMEOUT_SECONDS = 15.0
_FETCH_ATTEMPTS = 3
_FETCH_BACKOFF_SECONDS = 1.0
_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
_SAFE_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

_MEMORY_CACHE: dict[str, str] = {}
_CACHE_LOCK = threading.Lock()


def _parse_fasta_sequence(fasta_text: str) -> str:
    return "".join(
        line.strip() for line in fasta_text.splitlines()
        if line.strip() and not line.startswith(">")
    )


def _disk_cache_path(protein_code: str) -> Path | None:
    if not _SAFE_CODE_RE.fullmatch(protein_code):
        return None
    env_dir = os.environ.get("NOVA_PROTEIN_CACHE_DIR")
    if env_dir is not None:
        if not env_dir.strip():
            return None
        cache_dir = Path(env_dir)
    else:
        cache_dir = _DEFAULT_CACHE_DIR
    return cache_dir / f"{protein_code}.fasta"


def _read_disk_cache(protein_code: str) -> str | None:
    path = _disk_cache_path(protein_code)
    if path is None:
        return None
    try:
        if path.is_file():
            seq = _parse_fasta_sequence(path.read_text(encoding="utf-8"))
            if seq:
                return seq
    except OSError as e:
        bt.logging.warning(f"Failed reading cached sequence for {protein_code} from {path}: {e}")
    return None


def _write_disk_cache(protein_code: str, sequence: str) -> None:
    path = _disk_cache_path(protein_code)
    if path is None or not sequence:
        return
    tmp_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.parent / f".{protein_code}.fasta.tmp.{os.getpid()}.{threading.get_ident()}"
        tmp_path.write_text(f">{protein_code}\n{sequence}\n", encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError as e:
        bt.logging.warning(f"Failed writing cached sequence for {protein_code} to {path}: {e}")
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def _fetch_from_uniprot(protein_code: str) -> str | None:
    url = _UNIPROT_URL.format(protein_code=protein_code)
    try:
        timeout = float(os.environ.get("NOVA_UNIPROT_TIMEOUT", _DEFAULT_TIMEOUT_SECONDS))
    except ValueError:
        timeout = _DEFAULT_TIMEOUT_SECONDS
    timeout = max(1.0, timeout)

    for attempt in range(_FETCH_ATTEMPTS):
        if attempt > 0:
            time.sleep(_FETCH_BACKOFF_SECONDS * (2 ** (attempt - 1)))
        try:
            response = requests.get(url, timeout=timeout)
        except requests.RequestException as e:
            bt.logging.warning(
                f"UniProt request failed for {protein_code} "
                f"(attempt {attempt + 1}/{_FETCH_ATTEMPTS}): {e}"
            )
            continue

        if response.status_code == 200:
            amino_acid_sequence = _parse_fasta_sequence(response.text)
            if not amino_acid_sequence:
                bt.logging.warning(f"Retrieved empty sequence for {protein_code} from UniProt API")
                return None
            return amino_acid_sequence

        if response.status_code in _RETRYABLE_STATUS:
            bt.logging.warning(
                f"UniProt returned HTTP {response.status_code} for {protein_code} "
                f"(attempt {attempt + 1}/{_FETCH_ATTEMPTS})"
            )
            continue

        bt.logging.warning(f"UniProt returned HTTP {response.status_code} for {protein_code}")
        return None

    return None


def _apply_clip(sequence: str, clip_interval: tuple[int, int] | None) -> str:
    if clip_interval:
        return sequence[clip_interval[0]:clip_interval[1]]
    return sequence


def get_sequence_from_protein_code(protein_code: str, clip_interval: tuple[int, int] = None) -> str:
    """
    Get the amino acid sequence for a protein code.

    Resolution order:
      1. In-memory cache
      2. Persistent disk cache (~/.cache/nova/proteins/<code >.fasta or NOVA_PROTEIN_CACHE_DIR)
      3. UniProt REST API (with bounded timeout and short retry on transient failures)
      4. Hugging Face dataset ("Metanova/Proteins") fallback

    Full unclipped sequences are cached atomically on disk and in memory so
    transient or extended rest.uniprot.org outages do not stall scoring.
    """
    with _CACHE_LOCK:
        cached = _MEMORY_CACHE.get(protein_code)
    if cached:
        return _apply_clip(cached, clip_interval)

    disk_seq = _read_disk_cache(protein_code)
    if disk_seq:
        with _CACHE_LOCK:
            _MEMORY_CACHE[protein_code] = disk_seq
        return _apply_clip(disk_seq, clip_interval)

    sequence = _fetch_from_uniprot(protein_code)
    if sequence:
        with _CACHE_LOCK:
            _MEMORY_CACHE[protein_code] = sequence
        _write_disk_cache(protein_code, sequence)
        return _apply_clip(sequence, clip_interval)

    bt.logging.info(f"Failed to retrieve sequence for {protein_code} from UniProt API. Trying Hugging Face dataset.")
    try:
        dataset = load_dataset("Metanova/Proteins", split="train")

        for i in range(len(dataset)):
            if dataset[i]["Entry"] == protein_code:
                sequence = dataset[i]["Sequence"]
                bt.logging.info(f"Found sequence for {protein_code} in Hugging Face dataset")
                if sequence:
                    with _CACHE_LOCK:
                        _MEMORY_CACHE[protein_code] = sequence
                    _write_disk_cache(protein_code, sequence)
                    return _apply_clip(sequence, clip_interval)

        bt.logging.error(f"Could not find protein {protein_code} in Hugging Face dataset")
        return None

    except Exception as e:
        bt.logging.error(f"Error accessing Hugging Face dataset: {e}")
        return None



