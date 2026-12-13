import argparse
import os
import re
import subprocess

import numpy as np
import torch

WIDTH, HEIGHT, BATCH = 960, 720, 64


def geometry(path):
    size = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    ).stdout.split()[0]
    if size != "1280,720":
        return "scale=-2:720:flags=lanczos,crop=960:720"
    duration = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
        capture_output=True, text=True, check=True,
    ).stdout)
    log = subprocess.run(
        ["ffmpeg", "-nostdin", "-ss", str(duration / 2), "-i", path, "-an", "-frames:v", "300",
         "-vf", "cropdetect=limit=24:round=2:reset=0", "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    widths = re.findall(r"crop=(\d+):", log)
    if widths and int(widths[-1]) <= 1000:
        return "crop=960:720:160:0"
    return "scale=960:720:flags=lanczos"


def edges(frames, index, dim):
    def pick(offset):
        return torch.index_select(frames, dim, index + offset)

    jump = (pick(0) - pick(-1)).abs().amax(-1)
    before = (pick(-1) - pick(-2)).abs().amax(-1)
    after = (pick(1) - pick(0)).abs().amax(-1)
    return jump - 1.5 * torch.maximum(before, after)


def scan(path, device):
    process = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-nostdin", "-i", path, "-an", "-vf", geometry(path),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=WIDTH * HEIGHT * 3 * BATCH,
    )
    columns = torch.arange(8, WIDTH, 8, device=device)
    rows = torch.arange(8, HEIGHT, 8, device=device)
    results = []
    previous = None
    while True:
        data = process.stdout.read(WIDTH * HEIGHT * 3 * BATCH)
        count = len(data) // (WIDTH * HEIGHT * 3)
        if count == 0:
            break
        pixels = np.frombuffer(data[:count * WIDTH * HEIGHT * 3], np.uint8).reshape(count, HEIGHT, WIDTH, 3)
        frames = torch.from_numpy(pixels.copy()).to(device).float()
        vertical = edges(frames, columns, 2).reshape(count, 90, 8, 119).mean(2)
        horizontal = edges(frames, rows, 1).reshape(count, 89, 120, 8).mean(3)
        score = torch.minimum(
            torch.minimum(vertical[:, 1:-1, :-1], vertical[:, 1:-1, 1:]),
            torch.minimum(horizontal[:, :-1, 1:-1], horizontal[:, 1:, 1:-1]),
        )
        gray = frames.mean(3)
        sequence = torch.cat([gray[:1] if previous is None else previous, gray])
        results.append(torch.stack([
            (score > 18).sum((1, 2)).float(),
            gray.mean((1, 2)),
            (sequence[1:] - sequence[:-1]).abs().mean((1, 2)),
        ], 1).cpu())
        previous = gray[-1:]
    process.wait()
    return torch.cat(results).numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("clips", nargs="+")
    arguments = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(arguments.output, exist_ok=True)
    for path in arguments.clips:
        result = scan(path, device)
        np.save(os.path.join(arguments.output, os.path.basename(path) + ".npy"), result)
        print(f"{path}: {len(result)} frames, {int((result[:, 0] >= 10).sum())} with breakup")


main()
