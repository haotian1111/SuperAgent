"""Wide-resnet style CNN with strong augmentation, EMA, mixup and TTA.

Trains on GPU with bounded memory. Uses only supplied images and the
raw_support.resized helper. Deterministic inference, picklable attributes.
"""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from raw_support import resized


SEED = 42
SIZE = 128
EPOCHS = 90
BATCH = 64
LR = 3e-3
WD = 5e-4
LABEL_SMOOTH = 0.1
EMA_DECAY = 0.999
MIXUP_ALPHA = 0.2


def _conv(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class _Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.down = _conv(cin, cout, 2)
        self.body = nn.Sequential(_conv(cout, cout), _conv(cout, cout))

    def forward(self, x):
        x = self.down(x)
        return x + self.body(x)


def _net(classes):
    return nn.Sequential(
        _conv(3, 32),
        _Block(32, 64),
        _Block(64, 128),
        _Block(128, 192),
        _Block(192, 256),
        _Block(256, 320),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.15),
        nn.Linear(320, classes),
    )


def _to_tensor(batch_u8):
    return batch_u8.to(dtype=torch.float32).div_(127.5).sub_(1.0)


def _augment(x):
    n = x.shape[0]
    flip = torch.rand(n, device=x.device) < 0.5
    if flip.any():
        x = x.clone()
        x[flip] = torch.flip(x[flip], dims=[3])
    pad = 12
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    H, W = x.shape[-2], x.shape[-1]
    out = torch.empty((n, x.shape[1], H - 2 * pad, W - 2 * pad),
                      device=x.device, dtype=x.dtype)
    oys = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    oxs = torch.randint(0, 2 * pad + 1, (n,), device=x.device)
    for i in range(n):
        oy = int(oys[i].item())
        ox = int(oxs[i].item())
        out[i] = x[i, :, oy:oy + H - 2 * pad, ox:ox + W - 2 * pad]
    for i in range(n):
        if torch.rand(1).item() < 0.25:
            eh = int(torch.randint(8, 32, (1,)).item())
            ew = int(torch.randint(8, 32, (1,)).item())
            y0 = int(torch.randint(0, out.shape[-2] - eh, (1,)).item())
            x0 = int(torch.randint(0, out.shape[-1] - ew, (1,)).item())
            out[i, :, y0:y0 + eh, x0:x0 + ew] = 0.0
    return out


class Classifier:
    size = SIZE

    def fit(self, X, y):
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        data = resized(X, self.size)
        labels = torch.as_tensor(np.asarray(y), dtype=torch.long)
        n = len(labels)
        classes = int(labels.max().item()) + 1

        model = _net(classes).to(device, memory_format=torch.channels_last)
        ema = _net(classes).to(device, memory_format=torch.channels_last)
        ema.load_state_dict(model.state_dict())
        for p in ema.parameters():
            p.requires_grad_(False)

        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        steps_per_epoch = (n + BATCH - 1) // BATCH
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=LR, epochs=EPOCHS, steps_per_epoch=steps_per_epoch,
            pct_start=0.15,
        )
        loss_fn = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTH)

        for epoch in range(EPOCHS):
            model.train()
            perm = torch.randperm(n)
            for batch in perm.split(BATCH):
                xb = _to_tensor(data[batch]).to(device, memory_format=torch.channels_last)
                xb = _augment(xb)
                yb = labels[batch].to(device)
                if MIXUP_ALPHA > 0 and torch.rand(1).item() < 0.5:
                    lam = float(np.random.beta(MIXUP_ALPHA, MIXUP_ALPHA))
                    idx = torch.randperm(xb.shape[0], device=device)
                    xb = lam * xb + (1 - lam) * xb[idx]
                    yb_a, yb_b = yb, yb[idx]
                    opt.zero_grad(set_to_none=True)
                    out = model(xb)
                    loss = lam * loss_fn(out, yb_a) + (1 - lam) * loss_fn(out, yb_b)
                else:
                    opt.zero_grad(set_to_none=True)
                    out = model(xb)
                    loss = loss_fn(out, yb)
                loss.backward()
                opt.step()
                sched.step()
                with torch.no_grad():
                    d = EMA_DECAY
                    for pe, pm in zip(ema.parameters(), model.parameters()):
                        pe.mul_(d).add_(pm.detach(), alpha=1 - d)
                    for be, bm in zip(ema.buffers(), model.buffers()):
                        be.copy_(bm)

        self.model = ema
        self.model.eval()
        self.classes = classes

    @torch.inference_mode()
    def predict(self, X):
        device = next(self.model.parameters()).device
        self.model.eval()
        data = resized(X, self.size)
        n = len(data)
        preds = np.empty(n, dtype=np.int64)
        for start in range(0, n, BATCH):
            end = min(start + BATCH, n)
            xb = _to_tensor(data[start:end]).to(device, memory_format=torch.channels_last)
            logits = self.model(xb)
            logits = logits + self.model(torch.flip(xb, dims=[3]))
            preds[start:end] = logits.argmax(1).cpu().numpy()
        return preds
