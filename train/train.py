import argparse
import math
import os
import queue
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

from restore import batch, build, cost, risk_features, run_sequence, sequences, starts, to_tensor


def evaluate(model, pool, device, frames=None):
    model.eval()
    rows = []
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for sequence in pool:
            count = len(sequence) if frames is None else min(frames, len(sequence))
            previous = None
            last = None
            for step in range(count):
                received = to_tensor(sequence.received[step:step + 1], device)
                truth = to_tensor(sequence.truth[step:step + 1], device)
                risk = risk_features(torch.from_numpy(np.ascontiguousarray(sequence.risk[step:step + 1])).to(device))
                if previous is None or sequence.index[step] != sequence.index[step - 1] + 1:
                    previous = received
                    last = None
                output = model(received, risk, previous).float().clamp(0, 1)
                previous = output
                rows.append(
                    (
                        sequence.snr,
                        metrics(received, truth, last and (last[0], last[2])),
                        metrics(output, truth, last and (last[1], last[2])),
                    )
                )
                last = (received, output, truth)
    model.train()
    return rows


def metrics(picture, truth, last=None):
    error = (picture - truth).float()
    mse = error.pow(2).mean().item()
    blocks = F.avg_pool2d(error.abs().mean(1, keepdim=True), 8) * 255.0
    flicker = math.nan
    if last is not None:
        flicker = 255.0 * ((picture - last[0]) - (truth - last[1])).abs().mean().item()
    return 10 * math.log10(1.0 / max(mse, 1e-10)), (blocks > 12).float().mean().item(), flicker


def summarize(rows):
    lines = []
    for low, high in [(5, 7), (7, 9), (9, 11), (11, 13), (13, 17)]:
        chosen = [row for row in rows if low <= row[0] < high]
        if chosen:
            before = np.nanmean([row[1] for row in chosen], 0)
            after = np.nanmean([row[2] for row in chosen], 0)
            lines.append(
                f"snr {low}-{high}: psnr {before[0]:.2f} -> {after[0]:.2f} broken {100 * before[1]:.1f}% -> {100 * after[1]:.1f}%"
                f" flicker {before[2]:.2f} -> {after[2]:.2f}"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.expanduser("~/hdzero-data"))
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--length", type=int, default=6)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--arch", default="unet:48")
    parser.add_argument("--loaders", type=int, default=3)
    parser.add_argument("--sets", default="train")
    parser.add_argument("--tests", default="test")
    parser.add_argument("--teacher", default="")
    parser.add_argument("--teacher-arch", default="unet:48")
    parser.add_argument("--teacher-weight", type=float, default=0.5)
    parser.add_argument("--temporal", type=float, default=0.0)
    parser.add_argument("--edges", type=float, default=0.0)
    parser.add_argument("--init", default="")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--rate", type=float, default=3e-4)
    parser.add_argument("--name", default="unet48")
    arguments = parser.parse_args()
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    pool = [sequence for name in arguments.sets.split(",") for sequence in sequences(os.path.join(arguments.data, name))]
    train = [(sequence, starts(sequence, arguments.length)) for sequence in pool]
    train = [(sequence, choices) for sequence, choices in train if choices]
    print(f"training sequences {len(train)} frames {sum(len(sequence) for sequence, _ in train)}", flush=True)
    tests = {name: sequences(os.path.join(arguments.data, name)) for name in arguments.tests.split(",")}
    model = build(arguments.arch).to(device)
    if arguments.init:
        model.load_state_dict(torch.load(arguments.init, map_location=device))
    if arguments.evaluate_only:
        for name in arguments.tests.split(","):
            print(name, flush=True)
            print(summarize(evaluate(model, sequences(os.path.join(arguments.data, name)), device)), flush=True)
        return
    teacher = None
    if arguments.teacher:
        teacher = build(arguments.teacher_arch).to(device)
        teacher.load_state_dict(torch.load(arguments.teacher, map_location=device))
        teacher.eval()
        teacher.requires_grad_(False)
    print(f"{arguments.arch} parameters {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M cost {cost(model):.2f} GMAC/frame", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=arguments.rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, arguments.rate, total_steps=arguments.steps, pct_start=0.03)
    folder = os.path.join(arguments.data, "models")
    os.makedirs(folder, exist_ok=True)
    scaler = torch.amp.GradScaler()
    batches = queue.Queue(maxsize=6)

    def produce():
        while True:
            batches.put(batch(train, arguments.batch, arguments.length, arguments.crop, device))

    for _ in range(arguments.loaders):
        threading.Thread(target=produce, daemon=True).start()
    started = time.time()
    running = 0.0
    for step in range(1, arguments.steps + 1):
        received, truth, risk = batches.get()
        with torch.autocast("cuda", torch.float16):
            output = run_sequence(model, received, risk)
            if teacher is not None:
                with torch.no_grad():
                    guide = run_sequence(teacher, received, risk).float().clamp(0, 1)
        loss = (output.float() - truth).abs().mean()
        if teacher is not None:
            loss = loss + arguments.teacher_weight * (output.float() - guide).abs().mean()
        if arguments.temporal:
            change = output.float()[:, 1:] - output.float()[:, :-1]
            wanted = truth[:, 1:] - truth[:, :-1]
            loss = loss + arguments.temporal * (change - wanted).abs().mean()
        if arguments.edges:
            o = output.float()
            loss = loss + arguments.edges * (
                ((o[..., 1:, :] - o[..., :-1, :]) - (truth[..., 1:, :] - truth[..., :-1, :])).abs().mean()
                + ((o[..., 1:] - o[..., :-1]) - (truth[..., 1:] - truth[..., :-1])).abs().mean()
            )
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        running += loss.item()
        if step % 200 == 0:
            print(f"step {step} loss {running / 200:.4f} {time.time() - started:.0f}s", flush=True)
            running = 0.0
        if step % 2000 == 0 or step == arguments.steps:
            torch.save(model.state_dict(), os.path.join(folder, f"{arguments.name}.pt"))
            for name, test in tests.items():
                print(name, flush=True)
                print(summarize(evaluate(model, test[::4], device, frames=12)), flush=True)
    print("final", flush=True)
    for name, test in tests.items():
        print(name, flush=True)
        print(summarize(evaluate(model, test, device)), flush=True)


if __name__ == "__main__":
    main()
