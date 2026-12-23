import os
import random
from dotenv import load_dotenv
import bittensor as bt
from typing import List, Tuple

load_dotenv(override=True)

async def read_local_input_file(file_path, config, chain):
    """
    Loads input data from a local file for testing purposes.
    Expected format:
    uid|mol_name1,mol_name2,...|protein_sequence1,protein_sequence2,...
    Multiple lines supported. Creates random block numbers for each entry.
    """
    if not os.path.exists(file_path):
        bt.logging.error(f"Local input file not found: {file_path}")
        return None

    current_block = await chain.call(lambda st: st.get_current_block())
    uid_to_data = {}
    
    with open(file_path, 'r') as file:
        lines = file.readlines()
    
    for line in lines:
        uid, mol_names, protein_sequences = line.strip().split('|')
        uid = int(uid)
        mol_names = mol_names.split(',')
        protein_sequences = protein_sequences.split(',')
        uid_to_data[uid] = {
            'molecules': mol_names,
            'sequences': protein_sequences,
            'block_submitted': current_block - random.randint(11, 360),
        }
    return uid_to_data

def read_fasta(path: str) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    name = None
    seq_parts: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    items.append((name, "".join(seq_parts)))
                name = line[1:].split()[0]
                seq_parts = []
            else:
                seq_parts.append(line)
        if name is not None:
            items.append((name, "".join(seq_parts)))
    return items

def write_fasta(items: List[Tuple[str, str]], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for name, seq in items:
            f.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                f.write(seq[i:i+80] + "\n")