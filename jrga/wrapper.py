"""PraNet forward pass with an override for how each RA stage uses the previous map.

Each RA stage uses the previous prediction twice: in the MASK (1 - sigmoid(map)
multiplies the backbone features) and in the RESIDUAL (map is added to the output).
Here the two uses can receive different maps. Operations and their order are copied
from lib/PraNet_Res2Net.py so that, without injection, the outputs are identical.
"""
import torch
import torch.nn.functional as F

STAGES = ("ra4", "ra3", "ra2")
PATHS = ("mask", "residual")


class PraNetStages(torch.nn.Module):
    def __init__(self, pranet):
        super().__init__()
        self.net = pranet

    def forward(self, x, inject=None):
        """inject: {"ra4": {"mask": m, "residual": r}, "ra3": {...}, "ra2": {...}}.
        Each override is a LOGIT map of shape (B, 1, h, w) at the size of the previous
        stage's own output: 44 for ra4 (the PPD map), 11 for ra3, 22 for ra2.
        Any stage or path left out uses the true previous map, so later stages
        automatically receive whatever the corrupted stage produced.

        Returns {"logits": (res5, res4, res3, res2) at 352x352,
                 "native": [s5 (44), s4 (11), s3 (22), s2 (44)] before upsampling}."""
        inject = inject or {}
        for stage, paths in inject.items():  # a typo here would silently do nothing
            assert stage in STAGES, f"unknown stage {stage!r}"
            assert set(paths) <= set(PATHS), f"unknown path in {set(paths)}"

        n, r = self.net, self.net.resnet
        x = r.conv1(x)
        x = r.bn1(x)
        x = r.relu(x)
        x = r.maxpool(x)
        x1 = r.layer1(x)
        x2 = r.layer2(x1)
        x3 = r.layer3(x2)
        x4 = r.layer4(x3)
        x2_rfb, x3_rfb, x4_rfb = n.rfb2_1(x2), n.rfb3_1(x3), n.rfb4_1(x4)

        s5 = n.agg1(x4_rfb, x3_rfb, x2_rfb)                       # PPD map, 44x44
        lateral_5 = F.interpolate(s5, scale_factor=8, mode="bilinear")

        # ---- RA4 ----
        m, res = inject.get("ra4", {}).get("mask", s5), inject.get("ra4", {}).get("residual", s5)
        crop_mask = F.interpolate(m, scale_factor=0.25, mode="bilinear")
        crop_res = F.interpolate(res, scale_factor=0.25, mode="bilinear")
        a = -1 * torch.sigmoid(crop_mask) + 1
        a = a.expand(-1, 2048, -1, -1).mul(x4)
        a = n.ra4_conv1(a)
        a = F.relu(n.ra4_conv2(a))
        a = F.relu(n.ra4_conv3(a))
        a = F.relu(n.ra4_conv4(a))
        s4 = n.ra4_conv5(a) + crop_res                            # 11x11
        lateral_4 = F.interpolate(s4, scale_factor=32, mode="bilinear")

        # ---- RA3 ----
        m, res = inject.get("ra3", {}).get("mask", s4), inject.get("ra3", {}).get("residual", s4)
        crop_mask = F.interpolate(m, scale_factor=2, mode="bilinear")
        crop_res = F.interpolate(res, scale_factor=2, mode="bilinear")
        a = -1 * torch.sigmoid(crop_mask) + 1
        a = a.expand(-1, 1024, -1, -1).mul(x3)
        a = n.ra3_conv1(a)
        a = F.relu(n.ra3_conv2(a))
        a = F.relu(n.ra3_conv3(a))
        s3 = n.ra3_conv4(a) + crop_res                            # 22x22
        lateral_3 = F.interpolate(s3, scale_factor=16, mode="bilinear")

        # ---- RA2 ----
        m, res = inject.get("ra2", {}).get("mask", s3), inject.get("ra2", {}).get("residual", s3)
        crop_mask = F.interpolate(m, scale_factor=2, mode="bilinear")
        crop_res = F.interpolate(res, scale_factor=2, mode="bilinear")
        a = -1 * torch.sigmoid(crop_mask) + 1
        a = a.expand(-1, 512, -1, -1).mul(x2)
        a = n.ra2_conv1(a)
        a = F.relu(n.ra2_conv2(a))
        a = F.relu(n.ra2_conv3(a))
        s2 = n.ra2_conv4(a) + crop_res                            # 44x44
        lateral_2 = F.interpolate(s2, scale_factor=8, mode="bilinear")

        return {"logits": (lateral_5, lateral_4, lateral_3, lateral_2),
                "native": [s5, s4, s3, s2]}