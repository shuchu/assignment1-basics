# -*- coding: utf-8 -*-

import regex as re
from collections import defaultdict
from pathlib import Path
from loguru import logger

logger.add("assign_one.log")

PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]):
    """
    Returns:
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]
    """
    # pre-tokenization
    #counting_words(input_path, special_tokens)
    #summarize_counts(input_path)

    # Merge loop
    words = load_vocab('chunks_tr/final_cnt.final')

    cnt = 0
    vocab = []
    while len(vocab) < vocab_size:
        cnt +=1 
        logger.info(f"iteration: {cnt}, vocab size: {len(vocab)}")
        pairs_freq = count_bytes_pairs_freq(words)
        top_pair = find_top_freq(pairs_freq)
        print(top_pair)
        vocab.append(top_pair)
        words = update_vocab(words, top_pair)

    print(vocab)
    return vocab

def count_bytes_pairs_freq(vocab: dict[tuple[bytes], int]):
    """ count the frequency of each pair of bytes in the vocabulary.
    """
    pairs_freq = defaultdict(int)
    for bts, freq in vocab.items():
        for i in range(len(bts) - 1):
            pair = (bts[i], bts[i+1])
            pairs_freq[pair] += freq
    return pairs_freq

def find_top_freq(pairs: dict[tuple[bytes], int]):
    """ Find the pair of bytes with the highest frequency.
    """
    if not pairs:
        return (b"", 0)
    return max(pairs.items(), key=lambda x: x[1])

def update_vocab(vocab: dict[tuple[bytes], int], top_pair: tuple[bytes, int]):
    """ Update the vocabulary by merging the top pair of bytes.
    """
    new_vocab = {}
    pat, _ = top_pair

    for bts, freq in vocab.items():
        new_bts = []
        i = 0
        while i < len(bts):
            if i < len(bts) - 1 and (bts[i], bts[i+1]) == pat:
                new_bts.append(bts[i] + bts[i+1])
                i += 2
            else:
                new_bts.append(bts[i])
                i += 1
        new_vocab[tuple(new_bts)] = freq

    return new_vocab

  
def load_vocab(input_file: str) -> dict:
    data = {}
    with open(input_file, 'r') as f:
        for line in f:
            key, val = line.strip().split(":")
            key_encoded = key.encode("utf-8")
            data[tuple(bytes([b]) for b in key_encoded)] = int(val)
    return data

""" 
Count words
"""
def count_map(in_text: str, special_tokens: list[str]) -> list[tuple]:
    """ count the workd in "in_text" and remove the special token
    """
    in_text = in_text.strip()
    for st in special_tokens:
        # assume the special token exists at the beginning of each chunk (the in_text)
        # and only appears once
        if in_text.startswith(st):
            in_text = in_text[len(st):]
            break

    cnt = defaultdict(int)
    for word in re.finditer(PAT, in_text):
        w = word.group(0).strip()
        cnt[w] += 1

    return cnt


def counting_words(input_path: str, special_tokens: list[str]):
    """ Find all .txt files under input_path, and count the frequence of words.
    Save the results to .cnt
    """
    for fpath in Path(input_path).glob('*.txt'):
        text = fpath.read_text("utf-8")
        cnt = count_map(text,special_tokens)

        fname = str(fpath).rsplit('.')[0]
        with open(fname+'.cnt', 'w') as ff:
            for key, val in cnt.items():
                ff.write(f"{key}:{val}\n")


def summarize_counts(input_path):
    cnt = defaultdict(int)
    for fpath in Path(input_path).glob('*.cnt'):
        with fpath.open("r", encoding="utf-8") as f:
            for line in f:
                print(line)
                key, val = line.strip().split(":")
                cnt[key] += int(val)
             

    with open(f"{input_path}/final_cnt.final", 'w') as f:
        for key, val in cnt.items():
            f.write(f"{key}:{val}\n")


if __name__ == "__main__":
    import sys
    special_tokens = ['<|endoftext|>']

    file_dir = "chunks_tr/"

    train_bpe(file_dir, 6, special_tokens)
    

