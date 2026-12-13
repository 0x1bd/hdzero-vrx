import argparse
import os
import random
import subprocess

import numpy as np


def seconds(text):
    total = 0.0
    for part in text.split(":"):
        total = total * 60 + float(part)
    return total


def duration(path):
    output = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(output)


def usable(scan, frames):
    bad = (scan[:, 0] >= 10) | (scan[:, 1] < 20) | (scan[:, 2] < 0.05)
    bad = np.convolve(bad.astype(float), np.ones(61), "same") > 0
    good = np.concatenate([[0], np.cumsum(~bad)])
    return lambda first: first + frames <= len(scan) and good[first + frames] - good[first] == frames


def channel(rng):
    antennas = rng.choice([1, 2, 2])
    if antennas == 1:
        snr = rng.uniform(2.0, 12.0)
    else:
        snr = rng.uniform(-1.0, 9.0)
    leak = rng.choice([0, 0, 0, 0, 1, 2, 3, 4])
    overload = 1.0 if rng.random() < 0.3 else 0.0
    return antennas, round(snr, 1), rng.randint(0, 3), rng.choice([0, 1]), rng.choice([0, 6, 9]), leak, overload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("clips")
    parser.add_argument("--every", type=float, default=3.0)
    parser.add_argument("--frames", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20000)
    parser.add_argument("--scans", default="")
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)
    counters = {}
    margin = arguments.frames / 60.0
    for line in open(arguments.clips):
        fields = line.rstrip("\n").split("\t")
        if len(fields) < 2 or line.startswith("#"):
            continue
        path, name = fields[0], fields[1]
        scan = os.path.join(arguments.scans, os.path.basename(path) + ".npy")
        clean = usable(np.load(scan), arguments.frames) if arguments.scans else lambda first: True
        ranges = fields[2].split() if len(fields) > 2 and fields[2].strip() else [f"0-{duration(path)}"]
        for span in ranges:
            begin, end = (seconds(value) for value in span.split("-"))
            start = begin
            while start + margin <= end:
                if not clean(round(start * 60)):
                    start += 0.1
                    continue
                index = counters.get(name, 0)
                counters[name] = index + 1
                antennas, snr, fades, echoes, swing, leak, overload = channel(rng)
                seed = arguments.seed + len(counters) * 100000 + index
                print(f"{path}\t{start:.2f}\t{name}/{index:04d}\t{snr}\t{fades}\t{seed}\t{antennas}\t{echoes}\t{swing}\t{leak}\t{overload}")
                start += arguments.every


main()
