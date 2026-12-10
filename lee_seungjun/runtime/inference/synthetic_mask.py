"""Phase 12 class-agnostic visible-top segmentation from registered RGB-D."""
import numpy as np
import torch
from torch.nn import functional as F

from ..models.product import UNetLite


SIZE = (120, 160)


def mask_inputs(rgb, depth_m, device):
    color = torch.as_tensor(np.ascontiguousarray(rgb), device=device).movedim(-1, 1).float() / 255
    depth = torch.as_tensor(np.ascontiguousarray(depth_m), device=device).float()
    valid = torch.isfinite(depth) & (depth > .1) & (depth < 3.)
    metric = torch.where(valid, depth, 0.)
    return torch.cat((
        F.interpolate(color, size=SIZE, mode="bilinear", align_corners=False),
        F.interpolate(torch.stack((metric, valid.float()), 1), size=SIZE, mode="nearest"),
    ), 1)


class SyntheticTopMask:
    def __init__(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        self.model = UNetLite(5).cuda().eval()
        self.model.load_state_dict(state["model"])
        self.threshold = float(state["threshold"])

    @torch.inference_mode()
    def predict(self, rgb, depth):
        inputs = mask_inputs(rgb[None], depth[None].astype(np.float32) / 1000, "cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = self.model(inputs).float()
        values = F.interpolate(logits[:, None], size=depth.shape, mode="bilinear",
                               align_corners=False)[0, 0].sigmoid()
        return values.ge(self.threshold).cpu().numpy()
