import argparse
import resource
import math
import os
import queue
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from restore import batch, build, cost, risk_features, run_sequence, sequences, starts, step, to_tensor, warp


def truth_flow(truth, last_truth):
    def gray(picture):
        return cv2.resize((picture[0].float().mean(0) * 255).byte().cpu().numpy(), (480, 360), interpolation=cv2.INTER_AREA)

    flow = cv2.calcOpticalFlowFarneback(gray(truth), gray(last_truth), None, 0.5, 4, 21, 3, 5, 1.1, 0)
    flow = torch.from_numpy(flow).to(truth.device).permute(2, 0, 1)[None]
    return F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=False) * 2


def twitch(picture, truth, last, flow):
    moved = (picture - warp(last[0], flow)) - (truth - warp(last[1], flow))
    return 255.0 * moved[..., 16:-16, 16:-16].abs().mean().item()


def spectrum(picture, size=32):
    *lead, c, h, w = picture.shape
    tiles = picture.reshape(-1, c, h // size, size, w // size, size).permute(0, 1, 2, 4, 3, 5)
    return torch.fft.rfft2(tiles.float(), norm="ortho").abs()


def evaluate(model, pool, device, frames=None, gap=1):
    model.eval()
    rows = []
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for sequence in pool:
            count = len(sequence) if frames is None else min(frames, len(sequence))
            state = None
            last = None
            for index in range(count):
                received = to_tensor(sequence.received[index:index + 1], device)
                truth = to_tensor(sequence.truth[index:index + 1], device)
                risk = risk_features(torch.from_numpy(np.ascontiguousarray(sequence.risk[index:index + 1])).to(device))
                if index and sequence.index[index] - sequence.index[index - 1] > gap:
                    state = None
                if index and sequence.index[index] != sequence.index[index - 1] + 1:
                    last = None
                upcoming = None
                if index + 1 < count and sequence.index[index + 1] - sequence.index[index] <= gap:
                    upcoming = (
                        to_tensor(sequence.received[index + 1:index + 2], device),
                        risk_features(torch.from_numpy(np.ascontiguousarray(sequence.risk[index + 1:index + 2])).to(device)),
                    )
                output, state, _ = step(model, received, risk, state, upcoming)
                output = output.float().clamp(0, 1)
                flow = truth_flow(truth, last[2]) if last else None
                rows.append(
                    (
                        sequence.snr,
                        metrics(received, truth, last and (last[0], last[2], flow)),
                        metrics(output, truth, last and (last[1], last[2], flow)),
                    )
                )
                last = (received, output, truth)
    model.train()
    return rows


def metrics(picture, truth, last=None):
    error = (picture - truth).float()
    mse = error.pow(2).mean().item()
    blocks = F.avg_pool2d(error.abs().mean(1, keepdim=True), 8) * 255.0
    flicker = shaking = math.nan
    if last is not None:
        flicker = 255.0 * ((picture - last[0]) - (truth - last[1])).abs().mean().item()
        shaking = twitch(picture, truth, last, last[2])
    return 10 * math.log10(1.0 / max(mse, 1e-10)), (blocks > 12).float().mean().item(), flicker, shaking


def summarize(rows):
    lines = []
    for low, high in [(-2, 3), (3, 5), (5, 7), (7, 9), (9, 11), (11, 13), (13, 17)]:
        chosen = [row for row in rows if low <= row[0] < high]
        if chosen:
            before = np.nanmean([row[1] for row in chosen], 0)
            after = np.nanmean([row[2] for row in chosen], 0)
            lines.append(
                f"snr {low}-{high}: psnr {before[0]:.2f} -> {after[0]:.2f} broken {100 * before[1]:.1f}% -> {100 * after[1]:.1f}%"
                f" flicker {before[2]:.2f} -> {after[2]:.2f} twitch {before[3]:.2f} -> {after[3]:.2f}"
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
    parser.add_argument("--burn", type=int, default=0)
    parser.add_argument("--gap", type=int, default=1)
    parser.add_argument("--twitch", type=float, default=0.0)
    parser.add_argument("--flow", type=float, default=0.0)
    parser.add_argument("--motion", default="")
    parser.add_argument("--spectral", type=float, default=0.0)
    parser.add_argument("--freeze-motion", action="store_true")
    arguments = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_NOFILE, (resource.getrlimit(resource.RLIMIT_NOFILE)[1],) * 2)
    device = "cuda"
    torch.backends.cudnn.benchmark = True
    pool = [sequence for name in arguments.sets.split(",") for sequence in sequences(os.path.join(arguments.data, name))]
    frames = arguments.burn + arguments.length
    train = [(sequence, starts(sequence, frames, arguments.gap)) for sequence in pool]
    train = [(sequence, choices) for sequence, choices in train if choices]
    print(f"training sequences {len(train)} frames {sum(len(sequence) for sequence, _ in train)}", flush=True)
    tests = {name: sequences(os.path.join(arguments.data, name)) for name in arguments.tests.split(",")}
    model = build(arguments.arch).to(device)
    if arguments.init:
        state = torch.load(arguments.init, map_location=device)
        own = model.state_dict()
        for key, value in state.items():
            if key not in own or (arguments.motion and key.startswith("motion.")):
                continue
            if own[key].shape == value.shape:
                own[key] = value
            elif own[key].dim() == 4 and own[key].shape[0] == value.shape[0] and own[key].shape[2:] == value.shape[2:]:
                own[key] = torch.zeros_like(own[key])
                own[key][:, :value.shape[1]] = value
        model.load_state_dict(own)
    if arguments.motion:
        model.motion.load_state_dict(torch.load(arguments.motion, map_location=device))
    if arguments.freeze_motion:
        model.motion.requires_grad_(False)
    if arguments.evaluate_only:
        for name in arguments.tests.split(","):
            print(name, flush=True)
            print(summarize(evaluate(model, sequences(os.path.join(arguments.data, name)), device, gap=arguments.gap)), flush=True)
        return
    teacher = None
    if arguments.teacher:
        teacher = build(arguments.teacher_arch).to(device)
        teacher.load_state_dict(torch.load(arguments.teacher, map_location=device))
        teacher.eval()
        teacher.requires_grad_(False)
    print(f"{arguments.arch} parameters {sum(p.numel() for p in model.parameters()) / 1e6:.3f} M cost {cost(model):.2f} GMAC/frame", flush=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=arguments.rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, arguments.rate, total_steps=arguments.steps, pct_start=0.03)
    folder = os.path.join(arguments.data, "models")
    os.makedirs(folder, exist_ok=True)
    scaler = torch.amp.GradScaler()
    batches = queue.Queue(maxsize=6)

    def produce():
        while True:
            batches.put(batch(train, arguments.batch, frames, arguments.crop, device))

    for _ in range(arguments.loaders):
        threading.Thread(target=produce, daemon=True).start()
    started = time.time()
    running = 0.0
    for step in range(1, arguments.steps + 1):
        received, truth, risk = batches.get()
        with torch.autocast("cuda", torch.float16):
            output, flows = run_sequence(model, received, risk, arguments.burn)
            if teacher is not None:
                with torch.no_grad():
                    guide = run_sequence(teacher, received, risk, arguments.burn)[0].float().clamp(0, 1)
        earlier = truth[:, max(arguments.burn - 1, 0):-1]
        truth = truth[:, arguments.burn:]
        loss = (output.float() - truth).abs().mean()
        if arguments.flow and flows[0] is not None:
            offset = 0 if arguments.burn else 1
            loss = loss + arguments.flow * sum(
                (warp(earlier[:, index - offset], flows[index]) - truth[:, index]).abs().mean()
                for index in range(offset, truth.shape[1])
            ) / (truth.shape[1] - offset)
        if arguments.twitch and flows[0] is not None:
            o = output.float()
            loss = loss + arguments.twitch * sum(
                ((o[:, index] - warp(o[:, index - 1], flows[index].detach()))
                 - (truth[:, index] - warp(truth[:, index - 1], flows[index].detach()))).abs().mean()
                for index in range(1, truth.shape[1])
            ) / (truth.shape[1] - 1)
        if arguments.spectral:
            loss = loss + arguments.spectral * (spectrum(output.float()) - spectrum(truth)).abs().mean()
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
                print(summarize(evaluate(model, test[::2], device, frames=48, gap=arguments.gap)), flush=True)
    print("final", flush=True)
    for name, test in tests.items():
        print(name, flush=True)
        print(summarize(evaluate(model, test, device, gap=arguments.gap)), flush=True)


if __name__ == "__main__":
    main()
