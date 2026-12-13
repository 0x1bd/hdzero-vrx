import argparse
import os
import subprocess

import numpy as np
import torch

from restore import HEIGHT, WIDTH, Sequence, build, risk_features, step, to_tensor
from train import metrics, truth_flow


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence")
    parser.add_argument("output")
    parser.add_argument("--model", default=os.path.expanduser("~/hdzero-data/models/unet48.pt"))
    parser.add_argument("--arch", default="unet:48")
    parser.add_argument("--label", default="")
    parser.add_argument("--source", default="")
    arguments = parser.parse_args()
    device = "cuda"
    model = build(arguments.arch).to(device)
    model.load_state_dict(torch.load(arguments.model, map_location=device))
    model.eval()
    sequence = Sequence(arguments.sequence)
    labels = [f"received {arguments.label}", "network " + arguments.arch.replace(":", " ").replace(",", "-"), "clean HDZero"]
    text = ",".join(
        f"drawtext=text='{label}':x={10 + WIDTH * column}:y=10:fontsize=36:fontcolor=white:box=1:boxcolor=black@0.6"
        for column, label in enumerate(labels)
    )
    encoder = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{3 * WIDTH}x{HEIGHT}",
         "-r", "60", "-i", "-", "-vf", text, "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", arguments.output],
        stdin=subprocess.PIPE,
    )
    source = None
    if arguments.source:
        source = np.memmap(arguments.source, np.uint8, "r").reshape(-1, HEIGHT, WIDTH, 4)[..., :3]
    rows = []
    previous = None
    shown = None
    last = None
    frozen = 0
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for index in range(len(sequence)):
            received = to_tensor(sequence.received[index:index + 1], device)
            truth = to_tensor(sequence.truth[index:index + 1], device)
            risk = risk_features(torch.from_numpy(np.ascontiguousarray(sequence.risk[index:index + 1])).to(device))
            if previous is None or sequence.index[index] != sequence.index[index - 1] + 1:
                last = None
                if source is not None and shown is not None:
                    for missing in range(int(sequence.index[index - 1]) + 1, int(sequence.index[index])):
                        encoder.stdin.write(np.concatenate([*shown, source[missing % len(source)]], 1).tobytes())
                        frozen += 1
            output, previous, _ = step(model, received, risk, previous)
            output = output.float().clamp(0, 1)
            flow = truth_flow(truth, last[2]) if last else None
            rows.append(
                (
                    metrics(received, truth, last and (last[0], last[2], flow)),
                    metrics(output, truth, last and (last[1], last[2], flow)),
                )
            )
            last = (received, output, truth)
            picture = (output[0].permute(1, 2, 0) * 255.0 + 0.5).byte().cpu().numpy()
            shown = (np.asarray(sequence.received[index]), picture)
            frame = np.concatenate([sequence.received[index], picture, sequence.truth[index]], 1)
            encoder.stdin.write(frame.tobytes())
    encoder.stdin.close()
    encoder.wait()
    before, after = np.nanmean([row[0] for row in rows], 0), np.nanmean([row[1] for row in rows], 0)
    print(
        f"{arguments.label}: psnr {before[0]:.2f} -> {after[0]:.2f} broken {100 * before[1]:.1f}% -> {100 * after[1]:.1f}%"
        f" flicker {before[2]:.2f} -> {after[2]:.2f} twitch {before[3]:.2f} -> {after[3]:.2f}"
        f" frozen {frozen} of {frozen + len(rows)} frames"
    )


if __name__ == "__main__":
    main()
