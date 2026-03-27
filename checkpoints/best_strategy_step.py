import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class BestStrategy(nn.Module):
    """Discovered multi-feature update module for diffusion sampling.

    Computes 8 complementary features from the noisy latent, velocity/noise
    prediction, and intermediate denoiser features, outputting them as a
    stacked tensor for Ridge regression combination.

    Inputs (dict):
        z_t:         (N, D)  noisy latent in PCA space
        v_pred:      (N, D)  velocity prediction (flow matching) in PCA space
        t:           (N,)    timestep float in [0, 1]
        noise_rate:  (N, 1)  = t, broadcast-ready
        dit_early:   (N, D)  early transformer block features (PCA-projected)
        dit_mid:     (N, D)  middle transformer block features (PCA-projected)
    """

    def __init__(self, globals_pt_path=None, load_pretrained_globals=False):
        super().__init__()
        self.register_parameter('bilin_W', nn.Parameter(torch.randn(256, 256) * 0.02))
        self.register_parameter('gate_mlp_w1', nn.Parameter(torch.randn(64, 256) * 0.02))
        self.register_parameter('gate_mlp_w2', nn.Parameter(torch.randn(256, 64) * 0.02))
        self.register_parameter('tg_w', nn.Parameter(torch.randn(1, 256) * 0.02))
        self.register_parameter('tg_b', nn.Parameter(torch.randn(256) * 0.02))
        self.register_parameter('proj_mid', nn.Parameter(torch.randn(64, 256) * 0.02))
        self.register_parameter('proj_early', nn.Parameter(torch.randn(64, 256) * 0.02))
        self.register_parameter('norm_gate_w', nn.Parameter(torch.randn(1, 256) * 0.02))
        self.register_parameter('norm_gate_b', nn.Parameter(torch.randn(256) * 0.02))
        self.register_parameter('proj_cross', nn.Parameter(torch.randn(256, 64) * 0.02))
        if load_pretrained_globals:
            _here = os.path.dirname(os.path.abspath(__file__))
            _path = globals_pt_path or os.path.join(_here, 'best_strategy_step_globals.pt')
            if os.path.isfile(_path):
                try:
                    _state = torch.load(_path, map_location='cpu', weights_only=True)
                except TypeError:
                    _state = torch.load(_path, map_location='cpu')
                with torch.no_grad():
                    for _k, _v in _state.items():
                        if hasattr(self, _k):
                            getattr(self, _k).data.copy_(_v)

    def forward(self, input):
        early_features = input['dit_early'] @ self.proj_early.T
        mid_features = input['dit_mid'] @ self.proj_mid.T
        cross_early_mid = early_features * mid_features
        norm_gate = torch.sigmoid(
            input['z_t'].norm(dim=1, keepdim=True) * self.norm_gate_w + self.norm_gate_b)
        dim_gate = torch.sigmoid(
            F.relu(input['z_t'] @ self.gate_mlp_w1.T) @ self.gate_mlp_w2.T)
        x0_flow = input['z_t'] - input['noise_rate'] * input['v_pred']
        feat_1 = x0_flow * dim_gate
        feat_2 = input['z_t'] @ self.bilin_W.T * dim_gate
        feat_3 = input['v_pred'] @ self.bilin_W.T * dim_gate
        feat_4 = (input['z_t'] @ self.bilin_W.T
                  * torch.sigmoid(self.tg_w * input['t'].unsqueeze(-1) + self.tg_b))
        feat_5 = input['z_t'] @ self.bilin_W.T * norm_gate
        feat_6 = cross_early_mid @ self.proj_cross.T
        feat_7 = F.gelu(input['z_t'] @ self.bilin_W.T) * dim_gate
        output = torch.stack(
            [x0_flow, feat_1, feat_2, feat_3, feat_4, feat_5, feat_6, feat_7],
            dim=-1)
        return output
