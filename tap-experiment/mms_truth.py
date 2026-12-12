"""MMS forced-alignment ground truth for the tap experiment.

Runs the exported MMS aligner ONNX on a WAV + text and prints word
timings (torchaudio.functional.forced_align + the fairseq span logic).
"""
import math
import re
import sys
import wave

import numpy as np
import onnxruntime as ort
import torch
import torchaudio.functional as F

DIR = "/home/willwade/.cache/rust-tts-wrapper/mms-aligner"
WAV = sys.argv[1]
TEXT = sys.argv[2]


def load16k(path):
    with wave.open(path) as w:
        rate = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if rate == 16000:
        return data
    ratio = 16000.0 / rate
    n_out = int(len(data) * ratio)
    idx = np.arange(n_out) / ratio
    i0 = idx.astype(int)
    i1 = np.minimum(i0 + 1, len(data) - 1)
    frac = idx - i0
    return data[i0] * (1 - frac) + data[i1] * frac


def main():
    audio = load16k(WAV)
    sess = ort.InferenceSession(f"{DIR}/mms-aligner.onnx", providers=["CPUExecutionProvider"])
    logits = sess.run(None, {
        "waveform": audio[None, :].astype(np.float32),

    })[0][0]
    lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    lp = torch.tensor(lp)

    dictionary = {}
    with open(f"{DIR}/dictionary.txt") as f:
        dictionary = {l.strip(): i for i, l in enumerate(f.readlines())}
    text = re.sub("([^a-z' ])", " ", TEXT.lower())
    text = re.sub(" +", " ", text).strip()
    tokens = [c for c in text if c in dictionary]
    targets = torch.tensor([dictionary[c] for c in tokens], dtype=torch.int32)
    blank = dictionary["<blank>"]
    path, _ = F.forced_align(
        lp.unsqueeze(0), targets.unsqueeze(0),
        torch.tensor([lp.shape[0]]), torch.tensor([len(targets)]), blank=blank,
    )
    path = path.squeeze().tolist()

    # merge repeats
    segs, i1, i2 = [], 0, 0
    while i1 < len(path):
        while i2 < len(path) and path[i1] == path[i2]:
            i2 += 1
        segs.append((i1, i2 - 1))
        i1 = i2
    labels = [path[s] for s, _ in segs]

    words = text.split(" ")
    tok_idx = 0
    spans = []
    for wi, word in enumerate(words):
        letters = [c for c in word if c in dictionary]
        seg_ids = []
        for ch in letters:
            # next segment carrying this label
            while tok_idx < len(segs) and labels[tok_idx] != dictionary[ch]:
                tok_idx += 1
            if tok_idx < len(segs):
                seg_ids.append(tok_idx)
                tok_idx += 1
        if not seg_ids:
            continue
        k0, k1 = seg_ids[0], seg_ids[-1]
        start, end = segs[k0][0], segs[k1][1]
        if k0 > 0 and labels[k0 - 1] == blank:
            ps, pe = segs[k0 - 1]
            start = min(start, ps if wi == 0 else (ps + pe) // 2)
        if k1 + 1 < len(segs) and labels[k1 + 1] == blank:
            ns, ne = segs[k1 + 1]
            end = max(end, ne if wi == len(words) - 1 else (ns + ne) // 2)
        spans.append((word, start, end))

    stride = (len(audio) / 16000.0) / lp.shape[0] * 1000  # ms per frame
    print(f"emissions T={lp.shape[0]} stride={stride:.3f} ms, tokens={''.join(tokens)}")
    for wi, (word, s, e) in enumerate(spans):
        print(f"  word {wi} '{word}': {s * stride / 1000:.3f} .. {(e + 1) * stride / 1000:.3f}")


if __name__ == "__main__":
    main()
