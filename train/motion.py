import argparse
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from restore import HEIGHT, WIDTH, Sequence, risk_features, to_tensor, warp


def conv(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1), nn.LeakyReLU(0.1, inplace=True))


def correlate(a, b, radius):
    n, c, h, w = a.shape
    padded = F.pad(b, [radius] * 4)
    out = []
    for dy in range(2 * radius + 1):
        for dx in range(2 * radius + 1):
            out.append((a * padded[:, :, dy:dy + h, dx:dx + w]).mean(1, keepdim=True))
    return F.leaky_relu(torch.cat(out, 1), 0.1)


class Flow(nn.Module):
    def __init__(self, widths=(24, 32, 48, 64, 96), radius=3):
        super().__init__()
        self.radius = radius
        self.levels = nn.ModuleList()
        inputs = 3 * 4 + 4
        for w in widths:
            self.levels.append(nn.Sequential(conv(inputs, w, 2), conv(w, w)))
            inputs = w
        self.estimators = nn.ModuleList()
        self.heads = nn.ModuleList()
        self.ups = nn.ModuleList()
        corr = (2 * radius + 1) ** 2
        for index, w in enumerate(widths):
            extra = 0 if index == len(widths) - 1 else 2 + 32
            self.estimators.append(nn.Sequential(conv(corr + w + extra, 96), conv(96, 64), conv(64, 32)))
            self.heads.append(nn.Conv2d(32, 2, 3, padding=1))
            self.ups.append(nn.ConvTranspose2d(32, 32, 4, 2, 1))
        self.trust = nn.Sequential(conv(32 + 3 * 2, 32), nn.Conv2d(32, 1, 3, padding=1))

    def pyramid(self, picture, risk):
        x = torch.cat([F.pixel_unshuffle(picture, 2), F.avg_pool2d(risk, 2)], 1)
        features = []
        for level in self.levels:
            x = level(x)
            features.append(x)
        return features

    def forward(self, received, risk, previous, previous_risk=None):
        if previous_risk is None:
            previous_risk = torch.zeros_like(risk)
        now = self.pyramid(received, risk)
        before = self.pyramid(previous, previous_risk)
        flow = context = None
        flows = []
        for index in reversed(range(len(now))):
            a, b = now[index], before[index]
            scale = 2 ** (index + 2)
            if flow is None:
                x = torch.cat([correlate(a, b, self.radius), a], 1)
            else:
                flow = F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=False) * 2
                flow = flow[..., : a.shape[2], : a.shape[3]]
                moved = warp(b.float(), flow.float()).to(a.dtype)
                up = self.ups[index + 1](context)[..., : a.shape[2], : a.shape[3]]
                x = torch.cat([correlate(a, moved, self.radius), a, flow, up], 1)
            context = self.estimators[index](x)
            step = self.heads[index](context)
            flow = step if flow is None else flow + step
            flows.append((flow, scale))
        full = F.interpolate(flow, scale_factor=4, mode="bilinear", align_corners=False) * 4
        quarter = F.avg_pool2d(received, 4), F.avg_pool2d(warp(previous.float(), full.float()).to(previous.dtype), 4)
        trust = self.trust(torch.cat([context, *quarter], 1))
        trust = F.interpolate(trust, scale_factor=4, mode="bilinear", align_corners=False)
        return full, trust, flows


class Pieces:
    def __init__(self, roots):
        self.items = []
        for root in roots:
            for name in sorted(os.listdir(root)):
                path = os.path.join(root, name)
                if not os.path.exists(os.path.join(path, "flow.f16")):
                    continue
                sequence = Sequence(path)
                flow = np.memmap(os.path.join(path, "flow.f16"), np.float16, "r").reshape(-1, 360, 480, 2)
                valid = np.load(os.path.join(path, "valid.npy"), mmap_mode="r")
                frames = [k for k in range(1, len(sequence)) if sequence.index[k] - sequence.index[k - 1] <= 3 and valid[k].any()]
                if frames:
                    self.items.append((sequence, flow, valid, frames))


def load(item, k, clean_previous, device):
    sequence, flow, valid, _ = item
    received = to_tensor(sequence.received[k:k + 1], device)
    previous = to_tensor((sequence.truth if clean_previous else sequence.received)[k - 1:k], device)
    risk = risk_features(torch.from_numpy(np.ascontiguousarray(sequence.risk[k:k + 1])).to(device))
    previous_risk = torch.zeros_like(risk) if clean_previous else risk_features(
        torch.from_numpy(np.ascontiguousarray(sequence.risk[k - 1:k])).to(device))
    target = torch.from_numpy(np.ascontiguousarray(flow[k])).to(device).float().permute(2, 0, 1)[None]
    mask = torch.from_numpy(np.ascontiguousarray(valid[k])).to(device).float()[None, None]
    truth = to_tensor(sequence.truth[k:k + 1], device)
    before = to_tensor(sequence.truth[k - 1:k], device)
    return received, risk, previous, previous_risk, target, mask, truth, before


def batch(pieces, size, device):
    parts = []
    for _ in range(size):
        item = random.choice(pieces.items)
        parts.append(load(item, random.choice(item[3]), random.random() < 0.5, device))
    return [torch.cat(column) for column in zip(*parts)]


def losses(model, data):
    received, risk, previous, previous_risk, target, mask, truth, before = data
    full, trust, flows = model(received, risk, previous, previous_risk)
    total = 0.0
    for flow, scale in flows:
        factor = scale // 2
        t = F.adaptive_avg_pool2d(target, flow.shape[2:]) / factor
        m = (F.adaptive_avg_pool2d(mask, flow.shape[2:]) > 0.5).float()
        error = (flow.float() - t).norm(dim=1, keepdim=True)
        total = total + ((error + 0.01).pow(0.4) * m).sum() / m.sum().clamp(min=1) * (scale / 4) ** 0.5
    upsampled = F.interpolate(target, scale_factor=2, mode="bilinear", align_corners=False) * 2
    good = F.interpolate(mask, scale_factor=2, mode="nearest")
    epe = ((full.float() - upsampled).norm(dim=1, keepdim=True) * good).sum() / good.sum().clamp(min=1)
    matches = ((warp(before, full.float().detach()) - truth).abs().mean(1, keepdim=True) * 255 < 6).float()
    trust_loss = F.binary_cross_entropy_with_logits(trust.float(), matches)
    return total + 0.1 * trust_loss, epe.item(), trust_loss.item()


def evaluate(model, pieces, device, every=4):
    model.eval()
    rows = []
    with torch.no_grad(), torch.autocast("cuda", torch.float16):
        for item in pieces.items:
            for k in item[3][::every]:
                for clean in (False, True):
                    received, risk, previous, previous_risk, target, mask, truth, before = load(item, k, clean, device)
                    full, trust, _ = model(received, risk, previous, previous_risk)
                    upsampled = F.interpolate(target, scale_factor=2, mode="bilinear", align_corners=False) * 2
                    good = F.interpolate(mask, scale_factor=2, mode="nearest")
                    epe = ((full.float() - upsampled).norm(dim=1, keepdim=True) * good).sum() / good.sum()
                    zero = (upsampled.norm(dim=1, keepdim=True) * good).sum() / good.sum()
                    def psnr(flow):
                        error = ((warp(before, flow) - truth).pow(2).mean(1, keepdim=True) * good).sum() / good.sum()
                        return 10 * math.log10(1 / max(error.item(), 1e-10))
                    rows.append((item[0].snr, clean, epe.item(), zero.item(), psnr(full.float()), psnr(upsampled), psnr(upsampled * 0)))
    model.train()
    lines = []
    for clean in (False, True):
        for low, high in [(-2, 3), (3, 5), (5, 7), (7, 9), (9, 13), (13, 99)]:
            chosen = [r[2:] for r in rows if r[1] == clean and low <= r[0] < high]
            if chosen:
                m = np.mean(chosen, 0)
                lines.append(f"{'clean' if clean else 'broken'} previous, snr {low}-{high}: epe {m[0]:.2f} px (no motion {m[1]:.2f})"
                             f" warp psnr {m[2]:.2f} (teacher {m[3]:.2f}, no motion {m[4]:.2f})")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=os.path.expanduser("~/hdzero-data"))
    parser.add_argument("--sets", default="long,long2")
    parser.add_argument("--tests", default="longtest")
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--rate", type=float, default=4e-4)
    parser.add_argument("--init")
    parser.add_argument("--name", default="flowA")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args()
    device = "cuda"
    model = Flow().to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device))
    tests = Pieces([os.path.join(args.data, s) for s in args.tests.split(",")])
    print("parameters", sum(p.numel() for p in model.parameters()), "test pieces", len(tests.items), flush=True)
    if args.evaluate_only:
        print(evaluate(model, tests, device))
        return
    train = Pieces([os.path.join(args.data, s) for s in args.sets.split(",")])
    print("training pieces", len(train.items), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.rate, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.rate, total_steps=args.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()
    started = time.time()
    path = os.path.join(args.data, "models", args.name + ".pt")
    for number in range(1, args.steps + 1):
        data = batch(train, args.batch, device)
        with torch.autocast("cuda", torch.float16):
            loss, epe, trust = losses(model, data)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        if number % 200 == 0:
            print(f"step {number} loss {loss.item():.4f} epe {epe:.2f} trust {trust:.3f} {time.time() - started:.0f}s", flush=True)
        if number % 5000 == 0 or number == args.steps:
            torch.save(model.state_dict(), path)
            print(evaluate(model, tests, device, every=8), flush=True)


if __name__ == "__main__":
    main()
