"""Read saved logits back as probabilities."""
import os

import numpy as np
import torch
import torch.nn.functional as F


def load_probs(out_root, tag, ds, name, h, w):
    """(4, h, w) float32 probabilities of (res5, res4, res3, res2) at the original
    image size: upsample the logits first, then apply the sigmoid (as MyTest.py does)."""
    stem = os.path.splitext(name)[0]
    lg = np.load(os.path.join(out_root, "logits", tag, ds, stem + ".npy")).astype(np.float32)
    x = F.interpolate(torch.from_numpy(lg).unsqueeze(0), size=(h, w),
                      mode="bilinear", align_corners=False)
    return torch.sigmoid(x)[0].numpy()