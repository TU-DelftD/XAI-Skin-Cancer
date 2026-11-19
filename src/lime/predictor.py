import torch
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet50

from ..dataset.dataloader import get_transforms
from ..dataset.dataset import CLASSES
from ..models.CNN import SkinCancerCNN


def load_model(checkpoint, device):
    """Load the model with its validation transform and class order."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("architecture") == "resnet50":
        classes = saved["classes"]
        model = resnet50(weights=None, num_classes=len(classes))
        state = saved["model"]
        model.load_state_dict({
            key.removeprefix("backbone."): value
            for key, value in state.items() if key.startswith("backbone.")
        })
        image_size = saved["image_size"]
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size), antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(state["mean"].flatten().tolist(), state["std"].flatten().tolist()),
        ])
    elif "architecture" in saved:
        raise ValueError(f"Unsupported checkpoint architecture: {saved['architecture']}")
    else:
        classes = CLASSES
        model = SkinCancerCNN(num_classes=len(classes))
        model.load_state_dict(saved)
        transform = get_transforms(train=False)
    return model.to(device).eval(), transform, classes


def make_predict_fn(model, device, transform=None):
    """Build a LIME callback for batches of uint8 RGB images (N, H, W, 3)."""
    model.eval()
    if transform is None:
        transform = get_transforms(train=False)

    @torch.inference_mode()
    def predict_fn(images):
        batch = torch.stack([transform(Image.fromarray(image)) for image in images])
        return model(batch.to(device)).softmax(dim=1).cpu().numpy()

    return predict_fn
