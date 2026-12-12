import torch
import numpy as np
import cv2


def generate_gradcam_swin(model, input_tensor, target_class, device):
    model.eval()
    input_tensor = input_tensor.to(device)
    input_tensor.requires_grad = True

    activations = []
    gradients = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    target_layer = model.swin.layernorm

    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_backward_hook(backward_hook)

    outputs = model(input_tensor)
    logits = outputs.logits

    model.zero_grad()
    logits[0, target_class].backward()

    grads = gradients[0]
    acts = activations[0]

    weights = grads.mean(dim=1, keepdim=True)
    cam = (weights * acts).sum(dim=2)

    cam = cam.detach().cpu().numpy()[0]
    cam = np.maximum(cam, 0)

    cam = cam.reshape(7, 7)
    cam = cv2.resize(cam, (224, 224))

    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)

    forward_handle.remove()
    backward_handle.remove()

    return cam


def overlay_gradcam(image_path, cam, output_path):
    image = cv2.imread(image_path)
    image = cv2.resize(image, (224, 224))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 0.6, heatmap, 0.4, 0)

    cv2.imwrite(output_path, overlay)