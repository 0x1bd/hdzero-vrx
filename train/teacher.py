import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

HEIGHT, WIDTH = 720, 960


def load(path):
    truth = np.memmap(os.path.join(path, "truth.rgb"), np.uint8, "r").reshape(-1, HEIGHT, WIDTH, 3)
    index = np.fromfile(os.path.join(path, "index.u32"), np.uint32)
    return truth, index


def prepare(frames):
    x = torch.from_numpy(np.ascontiguousarray(frames)).cuda().permute(0, 3, 1, 2).float() / 255.0
    return x * 2 - 1


def sample(picture, flow):
    n, _, h, w = picture.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=picture.device), torch.arange(w, device=picture.device), indexing="ij")
    grid = torch.stack([(xs + flow[:, 0]) * 2 / (w - 1) - 1, (ys + flow[:, 1]) * 2 / (h - 1) - 1], -1)
    return F.grid_sample(picture, grid, padding_mode="border", align_corners=True)


def main():
    model = raft_large(weights=Raft_Large_Weights.DEFAULT).cuda().eval()
    for path in sys.argv[1:]:
        target = os.path.join(path, "flow.f16")
        if os.path.exists(target) or os.path.getsize(os.path.join(path, "truth.rgb")) == 0:
            continue
        truth, index = load(path)
        flows = np.zeros((len(truth), 360, 480, 2), np.float16)
        valid = np.zeros((len(truth), 360, 480), np.uint8)
        pairs = [k for k in range(1, len(truth)) if index[k] - index[k - 1] <= 3]
        with torch.no_grad():
            for start in range(0, len(pairs), 2):
                chosen = pairs[start:start + 2]
                now = prepare(truth[chosen])
                before = prepare(truth[[k - 1 for k in chosen]])
                backward = model(now, before, num_flow_updates=20)[-1]
                forward = model(before, now, num_flow_updates=20)[-1]
                mismatch = (backward + sample(forward, backward)).norm(dim=1)
                magnitude = backward.norm(dim=1) + sample(forward, backward).norm(dim=1)
                good = mismatch < 0.05 * magnitude + 1.0
                flows[chosen] = (F.avg_pool2d(backward, 2) / 2).permute(0, 2, 3, 1).cpu().numpy()
                valid[chosen] = (F.avg_pool2d(good[:, None].float(), 2)[:, 0] > 0.5).cpu().numpy()
        valid[[k for k in range(len(truth)) if k not in set(pairs)]] = 0
        np.save(os.path.join(path, "valid.npy"), valid)
        flows.tofile(target + ".part")
        os.replace(target + ".part", target)
        print(path, len(pairs), round(float(valid[pairs].mean()), 3), flush=True)


if __name__ == "__main__":
    main()
