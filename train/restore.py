import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HEIGHT, WIDTH = 720, 960
ROWS, COLUMNS = 90, 120


class Sequence:
    def __init__(self, path):
        self.path = path
        self.received = np.memmap(os.path.join(path, "received.rgb"), np.uint8, "r").reshape(-1, HEIGHT, WIDTH, 3)
        self.truth = np.memmap(os.path.join(path, "truth.rgb"), np.uint8, "r").reshape(-1, HEIGHT, WIDTH, 3)
        self.risk = np.memmap(os.path.join(path, "risk.f32"), np.float32, "r").reshape(-1, ROWS, COLUMNS, 4)
        self.index = np.fromfile(os.path.join(path, "index.u32"), np.uint32)
        with open(os.path.join(path, "channel.txt")) as file:
            snr, fades = file.read().split()
        self.snr, self.fades = float(snr), float(fades)

    def __len__(self):
        return len(self.index)


def sequences(root):
    found = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.getsize(os.path.join(path, "index.u32")) >= 4 * 4:
            found.append(Sequence(path))
    return found


def starts(sequence, length, gap=1):
    steps = np.diff(sequence.index.astype(np.int64)) <= gap
    return [start for start in range(len(sequence) - length + 1) if steps[start:start + length - 1].all()]


def risk_features(risk):
    mse = torch.log1p(risk[..., :3]) / 10.0
    header = risk[..., 3:4]
    features = torch.cat([mse, header], -1).permute(0, 3, 1, 2)
    return F.interpolate(features, scale_factor=8, mode="nearest")


def to_tensor(pixels, device):
    return torch.from_numpy(np.ascontiguousarray(pixels)).to(device).permute(0, 3, 1, 2).float() / 255.0


def frames(sequence, name, start, length, shape, dtype, rows):
    files = sequence.__dict__.setdefault("files", {})
    if name not in files:
        files[name] = os.open(os.path.join(sequence.path, name), os.O_RDONLY)
    row = int(np.prod(shape[1:])) * np.dtype(dtype).itemsize
    size = shape[0] * row
    parts = [os.pread(files[name], row * (rows.stop - rows.start), size * frame + row * rows.start) for frame in range(start, start + length)]
    return np.frombuffer(b"".join(parts), dtype).reshape(length, rows.stop - rows.start, *shape[1:])


def batch(pool, size, length, crop, device):
    received, truth, risk = [], [], []
    for _ in range(size):
        sequence, choices = random.choice(pool)
        start = random.choice(choices)
        y = random.randrange(0, (HEIGHT - crop) // 8 + 1) * 8
        x = random.randrange(0, (WIDTH - crop) // 16 + 1) * 16
        r = frames(sequence, "received.rgb", start, length, (HEIGHT, WIDTH, 3), np.uint8, range(y, y + crop))[:, :, x:x + crop]
        t = frames(sequence, "truth.rgb", start, length, (HEIGHT, WIDTH, 3), np.uint8, range(y, y + crop))[:, :, x:x + crop]
        k = frames(sequence, "risk.f32", start, length, (ROWS, COLUMNS, 4), np.float32, range(y // 8, (y + crop) // 8))[:, :, x // 8:(x + crop) // 8]
        if random.random() < 0.5:
            r, t, k = r[:, :, ::-1], t[:, :, ::-1], k[:, :, ::-1]
        received.append(r)
        truth.append(t)
        risk.append(k)
    received = to_tensor(np.stack(received).reshape(-1, crop, crop, 3), device).view(size, length, 3, crop, crop)
    truth = to_tensor(np.stack(truth).reshape(-1, crop, crop, 3), device).view(size, length, 3, crop, crop)
    risk = torch.from_numpy(np.ascontiguousarray(np.stack(risk))).to(device)
    risk = risk_features(risk.view(-1, crop // 8, crop // 8, 4)).view(size, length, 4, crop, crop)
    return received, truth, risk


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.LeakyReLU(0.1, inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.LeakyReLU(0.1, inplace=True),
    )


class Restorer(nn.Module):
    def __init__(self, width=48, levels=4):
        super().__init__()
        widths = [width * 2 ** level for level in range(levels)]
        self.encoders = nn.ModuleList()
        inputs = 10
        for w in widths:
            self.encoders.append(block(inputs, w))
            inputs = w
        self.middle = block(widths[-1], widths[-1] * 2)
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        inputs = widths[-1] * 2
        for w in reversed(widths):
            self.ups.append(nn.ConvTranspose2d(inputs, w, 2, stride=2))
            self.decoders.append(block(2 * w, w))
            inputs = w
        self.out = nn.Conv2d(widths[0], 3, 1)

    def forward(self, received, risk, previous):
        x = torch.cat([received, risk, previous], 1)
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.middle(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = decoder(torch.cat([up(x), skip], 1))
        return received + self.out(x)


def run_sequence(model, received, risk, burn=0):
    outputs, flows = [], []
    state = None

    def upcoming(index):
        return (received[:, index + 1], risk[:, index + 1]) if index + 1 < received.shape[1] else None

    with torch.no_grad():
        for index in range(burn):
            _, state, _ = step(model, received[:, index], risk[:, index], state, upcoming(index))
    if state is not None:
        state = tuple(part.detach() for part in state) if isinstance(state, tuple) else state.detach()
    for index in range(burn, received.shape[1]):
        output, state, flow = step(model, received[:, index], risk[:, index], state, upcoming(index))
        outputs.append(output)
        flows.append(flow)
    return torch.stack(outputs, 1), flows


class Compact(nn.Module):
    def __init__(self, scale, widths):
        super().__init__()
        self.scale = scale
        inputs = 6 * scale * scale + 4
        self.encoders = nn.ModuleList()
        for w in widths[:-1]:
            self.encoders.append(block(inputs, w))
            inputs = w
        self.middle = block(inputs, widths[-1])
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        inputs = widths[-1]
        for w in reversed(widths[:-1]):
            self.ups.append(nn.ConvTranspose2d(inputs, w, 2, stride=2))
            self.decoders.append(block(2 * w, w))
            inputs = w
        self.out = nn.Conv2d(inputs, 3 * scale * scale, 3, padding=1)

    def forward(self, received, risk, previous):
        s = self.scale
        x = torch.cat([F.pixel_unshuffle(received, s), F.pixel_unshuffle(previous, s), F.avg_pool2d(risk, s)], 1)
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.middle(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = decoder(torch.cat([up(x), skip], 1))
        return received + F.pixel_shuffle(self.out(x), s)


def warp(picture, flow):
    n, _, h, w = picture.shape
    ys, xs = torch.meshgrid(
        torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=picture.device),
        torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=picture.device),
        indexing="ij",
    )
    grid = torch.stack([xs + flow[:, 0] * (2 / w), ys + flow[:, 1] * (2 / h)], -1)
    return F.grid_sample(picture, grid.to(picture.dtype), padding_mode="border", align_corners=False)


class Motion(nn.Module):
    def __init__(self, widths=(32, 48, 64)):
        super().__init__()
        inputs = 6 * 4 + 4
        self.encoders = nn.ModuleList()
        for w in widths:
            self.encoders.append(block(inputs, w))
            inputs = w
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for w in reversed(widths[:-1]):
            self.ups.append(nn.ConvTranspose2d(inputs, w, 2, stride=2))
            self.decoders.append(block(2 * w, w))
            inputs = w
        self.out = nn.Conv2d(inputs, 2, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, received, risk, previous):
        x = torch.cat(
            [
                F.pixel_unshuffle(F.avg_pool2d(received, 4), 2),
                F.pixel_unshuffle(F.avg_pool2d(previous, 4), 2),
                F.avg_pool2d(risk, 8),
            ],
            1,
        )
        skips = []
        for index, encoder in enumerate(self.encoders):
            if index:
                x = F.max_pool2d(x, 2, ceil_mode=True)
            x = encoder(x)
            skips.append(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips[:-1])):
            x = decoder(torch.cat([up(x)[..., : skip.shape[2], : skip.shape[3]], skip], 1))
        return F.interpolate(self.out(x) * 8, scale_factor=8, mode="bilinear", align_corners=False)


class Memory(nn.Module):
    def __init__(self, widths, hidden=32, flow=False, ahead=False):
        super().__init__()
        self.hidden = hidden
        self.flow = flow
        self.ahead = ahead
        if flow:
            from motion import Flow
            self.motion = Flow()
        else:
            self.motion = Motion()
        inputs = 3 * 4 * 2 + 4 + hidden + int(flow) + 17 * int(ahead)
        self.encoders = nn.ModuleList()
        for w in widths[:-1]:
            self.encoders.append(block(inputs, w))
            inputs = w
        self.middle = block(inputs, widths[-1])
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        inputs = widths[-1]
        for w in reversed(widths[:-1]):
            self.ups.append(nn.ConvTranspose2d(inputs, w, 2, stride=2))
            self.decoders.append(block(2 * w, w))
            inputs = w
        self.out = nn.Conv2d(inputs, 3 * 4 + hidden, 3, padding=1)

    def step(self, received, risk, state, upcoming=None):
        n, _, h, w = received.shape
        if state is None:
            previous = received
            memory = received.new_zeros(n, self.hidden, h // 2, w // 2)
        else:
            previous, memory = state
        if self.flow:
            flow, trust, _ = self.motion(received, risk, previous)
            flow = flow.float()
            extra = [F.avg_pool2d(torch.sigmoid(trust), 2).to(received.dtype)]
        else:
            flow = self.motion(received, risk, previous).float()
            extra = []
        previous = warp(previous.float(), flow).to(received.dtype)
        memory = warp(memory.float(), F.avg_pool2d(flow, 2) / 2).to(received.dtype)
        if self.ahead:
            following, following_risk = upcoming if upcoming is not None else (received, risk)
            forward, forward_trust, _ = self.motion(received, risk, following)
            forward = forward.float()
            following = warp(following.float(), forward).to(received.dtype)
            following_risk = warp(following_risk.float(), forward).to(received.dtype)
            extra += [F.pixel_unshuffle(following, 2), F.avg_pool2d(following_risk, 2), F.avg_pool2d(torch.sigmoid(forward_trust), 2).to(received.dtype)]
        x = torch.cat([F.pixel_unshuffle(received, 2), F.pixel_unshuffle(previous, 2), F.avg_pool2d(risk, 2), memory, *extra], 1)
        skips = []
        for encoder in self.encoders:
            x = encoder(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.middle(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = decoder(torch.cat([up(x), skip], 1))
        x = self.out(x)
        output = received + F.pixel_shuffle(x[:, :12], 2)
        return output, (output.clamp(0, 1), torch.tanh(x[:, 12:])), flow


def step(model, received, risk, state, upcoming=None):
    if isinstance(model, Memory):
        return model.step(received, risk, state, upcoming)
    output = model(received, risk, received if state is None else state)
    return output, output.clamp(0, 1), None


def build(arch):
    kind, *rest = arch.split(":")
    if kind == "unet":
        return Restorer(int(rest[0]))
    if kind == "memory":
        return Memory([int(w) for w in rest[0].split(",")], int(rest[1]) if len(rest) > 1 else 32, "flow" in rest[2:], "ahead" in rest[2:])
    return Compact(int(rest[0]), [int(w) for w in rest[1].split(",")])


def cost(model, device="cuda"):
    from torch.utils.flop_counter import FlopCounterMode
    received = torch.zeros(1, 3, HEIGHT, WIDTH, device=device)
    risk = torch.zeros(1, 4, HEIGHT, WIDTH, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        step(model, received, risk, None)
    return counter.get_total_flops() / 2 / 1e9
