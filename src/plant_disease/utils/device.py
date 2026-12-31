import torch


def get_device(request="auto"):
    if request != "cpu" and torch.backends.mps.is_available():
        try:
            layer = torch.nn.Conv2d(3, 8, 3).to("mps")
            layer(torch.rand(2, 3, 32, 32, device="mps")).mean().backward()
            torch.mps.synchronize()
            return "mps"
        except RuntimeError:
            if request == "mps":
                raise
    if request == "mps":
        raise RuntimeError("Metal unavailable")
    return "cpu"
