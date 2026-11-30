"""Shared byte-text helpers for the far-context scripts: window hashing, context keys, story index."""

import re

import numpy as np

EOS = 3
TABLE = np.random.Generator(np.random.PCG64(0x5EED)).bit_generator.random_raw(256).astype(np.uint64)
BASE = 0x9E3779B97F4A7C15
WORD = np.zeros(256, bool)
WORD[48:58] = WORD[65:91] = WORD[97:123] = WORD[128:] = True
TOKEN = re.compile(rb"[A-Za-z0-9\x80-\xff]+")


def window_hashes(t, n):
    """64-bit polynomial hashes of every length-n window (random byte table, binary composition); out[i] = t[i:i+n]."""
    size = len(t)
    if n == 0:
        return np.zeros(size + 1, np.uint64)
    cur, cur_len, res, res_len = TABLE[t], 1, None, 0
    while n:
        if n & 1:
            if res is None:
                res, res_len = cur, cur_len
            else:
                keep = size - (res_len + cur_len) + 1
                res = res[:keep] * np.uint64(pow(BASE, cur_len, 2**64)) + cur[res_len:res_len + keep]
                res_len += cur_len
        n >>= 1
        if n:
            keep = len(cur) - cur_len
            cur = cur[:keep] * np.uint64(pow(BASE, cur_len, 2**64)) + cur[cur_len:cur_len + keep]
            cur_len *= 2
    return res


def context_keys(t, cs, n):
    """Positions p whose preceding n bytes lie inside one story (no EOS): returns (p, hash key, next byte)."""
    size = len(t)
    keys = window_hashes(t, n)[:size - n]
    ok = (cs[n:size] - cs[:size - n]) == 0
    idx = np.flatnonzero(ok) + n
    return idx, keys[ok], t[idx]


def group_ids(sorted_keys):
    """Run index of each element of a sorted key array."""
    new = np.empty(len(sorted_keys), bool)
    new[0] = True
    np.not_equal(sorted_keys[1:], sorted_keys[:-1], out=new[1:])
    return np.cumsum(new, dtype=np.int64) - 1


def count_triplets(key, nxt):
    """Per element: count of same (key,next), count of same key, number of distinct next under key."""
    order = np.argsort(key, kind="stable")
    gid = group_ids(key[order])
    packed = (gid << 8) | nxt[order]
    uniq, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)
    group_size = np.bincount(gid)
    types = np.bincount(uniq >> 8, minlength=len(group_size))
    out = np.empty((3, len(key)), np.uint32)
    out[0, order] = counts[inverse.reshape(-1)]
    out[1, order] = group_size[gid]
    out[2, order] = types[gid]
    return out


def esc(raw):
    """ASCII-safe rendering of bytes."""
    text = bytes(raw).decode("latin-1").replace(chr(10), "<NL>").replace(chr(EOS), "<EOS>")
    return "".join(c if 32 <= ord(c) < 127 else "?" for c in text)


def story_index(t):
    """Prefix count of EOS bytes (story id of each position) and the start offset of every story."""
    return np.r_[0, np.cumsum(t == EOS, dtype=np.int32)], np.r_[0, np.flatnonzero(t == EOS) + 1]
