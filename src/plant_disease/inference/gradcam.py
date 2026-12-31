import numpy as np
import torch
from PIL import Image

from plant_disease.models.factory import target


def generate_gradcam(model, arch, x, index, image):
    features = []
    handle = target(model, arch).register_forward_hook(
        lambda m, args, out: features.append(out)
    )
    try:
        with torch.enable_grad():
            score = model(x.detach().requires_grad_())[0, index]
            fmap = features[0]
            grad = torch.autograd.grad(score, fmap)[0]
            cam = (grad.mean((2, 3), keepdim=True) * fmap).sum(1)[0].relu().detach()
            cam = cam / cam.max().clamp_min(1e-10)
            heat = np.array(
                Image.fromarray(cam.numpy()).resize(
                    image.size, Image.Resampling.BILINEAR
                )
            )
            overlay = np.stack(
                [np.ones_like(heat) * 255, 205 * (1 - heat), 50 * heat], axis=-1
            )
            alpha = 0.68 * heat[:, :, None]
            return Image.fromarray(
                ((1 - alpha) * np.array(image) + alpha * overlay).astype("uint8")
            )
    finally:
        handle.remove()
