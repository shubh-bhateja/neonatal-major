"""Load the exact ImageNet initialization, offline when bundled with the release."""
from pathlib import Path
import torch,io,hashlib
from torchvision.models import efficientnet_b0,EfficientNet_B0_Weights

def efficientnet(pretrained=True):
    if not pretrained:return efficientnet_b0(weights=None)
    path=Path(__file__).resolve().parents[1]/'assets/efficientnet_b0_rwightman-7f5810bc.pth'
    if path.exists():
        model=efficientnet_b0(weights=None)
        payload=path.read_bytes()
        if not hashlib.sha256(payload).hexdigest().startswith('7f5810bc'):
            raise ValueError('Bundled ImageNet weights failed their source checksum')
        model.load_state_dict(torch.load(io.BytesIO(payload),map_location='cpu',weights_only=True))
        return model
    return efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
