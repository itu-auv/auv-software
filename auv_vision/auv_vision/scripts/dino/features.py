"""Dense patch features from a DINOv3 backbone.

The image is resized so both sides are multiples of the patch size, passed
through the ViT, and the patch tokens are returned as an (h, w, C) grid of
L2-normalised vectors. One vector describes one patch x patch pixel square.

torch and transformers are imported only when a model is loaded, so the rest
of the package (reference files, matching, tests) works without them.
"""

import cv2
import numpy as np

DEFAULT_MODEL = "facebook/dinov3-vits16-pretrain-lvd1689m"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def pick_device(device=None):
    import torch

    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DinoFeatureExtractor:
    def __init__(self, model_name=DEFAULT_MODEL, device=None, input_long_side=448):
        import torch
        from transformers import AutoModel

        self.torch = torch
        self.model_name = model_name
        self.device = pick_device(device)
        self.input_long_side = int(input_long_side)

        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval().to(self.device)
        self.use_half = self.device == "cuda"
        if self.use_half:
            self.model.half()

        cfg = self.model.config
        self.patch_size = int(cfg.patch_size)
        # DINOv3 puts CLS + register tokens before the patch tokens
        self.num_prefix_tokens = 1 + int(getattr(cfg, "num_register_tokens", 0) or 0)
        self.feature_dim = int(cfg.hidden_size)

    def input_size(self, height, width):
        """Model input (H, W): long side ~input_long_side, both multiples of patch."""
        scale = self.input_long_side / float(max(height, width))
        p = self.patch_size
        h = max(p, int(round(height * scale / p)) * p)
        w = max(p, int(round(width * scale / p)) * p)
        return h, w

    def _preprocess(self, bgr):
        h, w = self.input_size(*bgr.shape[:2])
        resized = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        tensor = self.torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)
        tensor = tensor.to(self.device)
        if self.use_half:
            tensor = tensor.half()
        return tensor, h // self.patch_size, w // self.patch_size

    def extract(self, bgr):
        """BGR uint8 image -> (grid_h, grid_w, C) float32, unit length per patch."""
        torch = self.torch
        with torch.inference_mode():
            tensor, gh, gw = self._preprocess(bgr)
            out = self.model(pixel_values=tensor).last_hidden_state[0]
            patches = out[self.num_prefix_tokens :].float()
            patches = torch.nn.functional.normalize(patches, dim=-1)
            return patches.reshape(gh, gw, -1).cpu().numpy()
