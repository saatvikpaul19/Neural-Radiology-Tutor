import torch
import torch.nn.functional as F


class GradCAMPP:

    def __init__(self, encoder, target_layer_name="features"):
        self.encoder = encoder
        self.target_layer = getattr(encoder, target_layer_name)
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self):
        def fwd_hook(module, inp, out):
            self.activations = out

        def bwd_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        self.target_layer.register_forward_hook(fwd_hook)
        self.target_layer.register_backward_hook(bwd_hook)

    def __call__(self, conv_feat, class_logit):

        self.encoder.zero_grad()
        if class_logit.ndim > 0:
            loss = class_logit.sum()
        else:
            loss = class_logit
        loss.backward(retain_graph=True)

        grads = self.gradients      
        acts = self.activations     

        grads_pow_2 = grads ** 2
        grads_pow_3 = grads ** 3
        sum_acts = acts.sum(dim=(2, 3), keepdim=True)

        eps = 1e-8
        alpha_num = grads_pow_2
        alpha_den = 2 * grads_pow_2 + sum_acts * grads_pow_3 + eps
        alpha = alpha_num / alpha_den

        weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)  

        cam = (weights * acts).sum(dim=1)  
        cam = F.relu(cam)

        B, H, W = cam.shape
        cam_flat = cam.view(B, -1)
        cam_min = cam_flat.min(dim=1, keepdim=True)[0]
        cam_max = cam_flat.max(dim=1, keepdim=True)[0]
        cam_norm = (cam_flat - cam_min) / (cam_max - cam_min + eps)
        return cam_norm.view(B, H, W).detach()
