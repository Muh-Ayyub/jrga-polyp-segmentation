"""Load the released PraNet and test data exactly as the original MyTest.py does."""
import os
from unittest import mock

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image

import lib.PraNet_Res2Net as _pranet_module
from lib.Res2Net_v1b import res2net50_v1b_26w_4s

_IMG_TF = T.Compose([
    T.Resize((352, 352)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def build_pranet(weights_path, device="cuda"):
    """PraNet's constructor tries to download ImageNet weights; we skip that
    (our checkpoint already holds every weight) without editing lib/."""
    def _no_pretrain(*args, **kwargs):
        kwargs["pretrained"] = False
        return res2net50_v1b_26w_4s(*args, **kwargs)

    with mock.patch.object(_pranet_module, "res2net50_v1b_26w_4s", _no_pretrain):
        model = _pranet_module.PraNet()
    if weights_path is not None:  # None = random init (used by unit tests)
        model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    return model.to(device).eval()


def list_pairs(dataset_dir):
    """Return sorted (name, image_path, mask_path) for one test set."""
    img_dir = os.path.join(dataset_dir, "images")
    msk_dir = os.path.join(dataset_dir, "masks")
    names = sorted(f for f in os.listdir(img_dir) if f.endswith((".png", ".jpg")))
    return [(n, os.path.join(img_dir, n),
             os.path.join(msk_dir, os.path.splitext(n)[0] + ".png")) for n in names]


def load_image(path):
    """Image as a (1, 3, 352, 352) normalised tensor."""
    return _IMG_TF(Image.open(path).convert("RGB")).unsqueeze(0)


def load_mask(path):
    """Binary mask (bool, original H x W). Scaled by its max, then thresholded at 0.5."""
    m = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return (m / (m.max() + 1e-8)) > 0.5