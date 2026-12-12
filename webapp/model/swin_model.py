import torch
from transformers import SwinForImageClassification

NUM_CLASSES = 12   # 🔥 SESUAI MODEL TRAINING

def load_swin_model(weight_path, device):
    model = SwinForImageClassification.from_pretrained(
        "microsoft/swin-tiny-patch4-window7-224",
        num_labels=NUM_CLASSES,
        ignore_mismatched_sizes=True
    )

    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict, strict=False)

    model.to(device)
    model.eval()
    return model