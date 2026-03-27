#!/usr/bin/env python3
"""
Quick start: use the discovered multi-feature module to generate images
with Flux.1 Schnell using velocity correction for 50% fewer steps.

Requires:
    - Cached PCA trajectories (from scripts/cache_trajectories.py)
    - Pretrained weights (checkpoints/best_strategy_step_globals.pt)

Usage:
    python quick_start.py \
        --cache_dir ../cached_trajectories \
        --prompt "A majestic snow leopard resting on a rocky mountain ledge"
"""

import argparse
import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description="Generate images with evolved sampler")
    parser.add_argument('--prompt', type=str,
                        default="A majestic snow leopard resting on a rocky mountain ledge at sunset")
    parser.add_argument('--cache_dir', type=str, required=True,
                        help='Path to cached_trajectories/')
    parser.add_argument('--checkpoint_dir', type=str,
                        default=os.path.join(os.path.dirname(__file__), '..', 'checkpoints'))
    parser.add_argument('--n_steps', type=int, default=2,
                        help='Number of denoising steps (default: 2, vs 4 for standard)')
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default='output.png')
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    PCA_DIM = 256

    # --- Load PCA ---
    d = dict(map_location='cpu', weights_only=True)
    pca_comp = torch.load(os.path.join(args.cache_dir, 'pca_components.pt'), **d)
    pca_mean = torch.load(os.path.join(args.cache_dir, 'pca_mean.pt'), **d)
    mid_comp = torch.load(os.path.join(args.cache_dir, 'dit_mid_pca_components.pt'), **d)
    mid_mean = torch.load(os.path.join(args.cache_dir, 'dit_mid_pca_mean.pt'), **d)
    early_comp = torch.load(os.path.join(args.cache_dir, 'dit_early_pca_components.pt'), **d)
    early_mean = torch.load(os.path.join(args.cache_dir, 'dit_early_pca_mean.pt'), **d)

    # --- Load BestStrategy module ---
    sys.path.insert(0, os.path.abspath(args.checkpoint_dir))
    from best_strategy_step import BestStrategy
    strategy = BestStrategy(
        globals_pt_path=os.path.join(args.checkpoint_dir, 'best_strategy_step_globals.pt'),
        load_pretrained_globals=True)
    strategy.eval()

    # --- Fit Ridge on training data ---
    print("Fitting Ridge on cached training data...")
    z_t = torch.load(os.path.join(args.cache_dir, 'z_t_pca.pt'), **d)
    v_pred = torch.load(os.path.join(args.cache_dir, 'v_pred_pca.pt'), **d)
    x0_pca = torch.load(os.path.join(args.cache_dir, 'x0_pca.pt'), **d)
    t_all = torch.load(os.path.join(args.cache_dir, 'timesteps.pt'), **d)
    mid_pca = torch.load(os.path.join(args.cache_dir, 'dit_mid_pca.pt'), **d)
    early_pca = torch.load(os.path.join(args.cache_dir, 'dit_early_pca.pt'), **d)

    with torch.no_grad():
        inp = {
            'z_t': z_t, 'v_pred': v_pred, 't': t_all,
            'noise_rate': t_all.unsqueeze(1),
            'signal_rate': (1.0 - t_all).unsqueeze(1),
            'dit_early': early_pca, 'dit_mid': mid_pca,
        }
        feats = strategy(inp)
    phi = torch.cat([feats[:, :, i] for i in range(feats.shape[2])], dim=1).float()
    feat_mu = phi.mean(dim=0)
    feat_std = phi.std(dim=0).clamp(min=1e-12)
    phi_std = (phi - feat_mu) / feat_std

    alphas = torch.logspace(-4, 4, 17).double()
    Phi_d = phi_std.double()
    Y_d = x0_pca.double()
    U, S, Vt = torch.linalg.svd(Phi_d, full_matrices=False)
    S2 = S ** 2
    best_mse, best_alpha = float('inf'), alphas[0]
    for alpha in alphas:
        h = (U ** 2) @ (S2 / (S2 + alpha))
        h = h.clamp(max=1.0 - 1e-12)
        W = Vt.T @ ((S / (S2 + alpha)).unsqueeze(1) * (U.T @ Y_d))
        E = Y_d - Phi_d @ W
        loo_mse = ((E / (1.0 - h).unsqueeze(1)) ** 2).sum(1).mean().item()
        if loo_mse < best_mse:
            best_mse, best_alpha = loo_mse, alpha
    W_ridge = Vt.T @ ((S / (S2 + best_alpha)).unsqueeze(1) * (U.T @ Y_d))
    W_ridge = W_ridge.float()
    print(f"  Ridge alpha={float(best_alpha):.4f}")

    del z_t, v_pred, x0_pca, t_all, mid_pca, early_pca, feats, phi, phi_std
    import gc; gc.collect()

    # --- Load Flux ---
    print("Loading Flux.1-schnell...")
    from diffusers import FluxPipeline
    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
    pipe.to(args.device)

    transformer = pipe.transformer
    vae_sf = pipe.vae_scale_factor
    latent_h, latent_w = args.height // vae_sf, args.width // vae_sf
    n_channels = transformer.config.in_channels // 4
    n_double = len(transformer.transformer_blocks)
    hook_outputs = {}

    def make_hook(name):
        def hook_fn(module, inp, output):
            out = output[1] if isinstance(output, tuple) else output
            hook_outputs[name] = out.float().mean(dim=1).detach().cpu()
        return hook_fn

    handles = [
        transformer.transformer_blocks[min(4, n_double - 1)]
            .register_forward_hook(make_hook('dit_early')),
        transformer.transformer_blocks[-1]
            .register_forward_hook(make_hook('dit_mid')),
    ]

    orig_step = pipe.scheduler.step
    counter = [0]

    def evolved_step(model_output, timestep, sample, *a, **kw):
        sigma = float(pipe.scheduler.sigmas[counter[0]])

        if 0.02 <= sigma <= 0.98:
            z_sp = FluxPipeline._unpack_latents(
                sample.detach().float(), args.height, args.width, vae_sf).cpu()
            v_sp = FluxPipeline._unpack_latents(
                model_output.detach().float(), args.height, args.width, vae_sf).cpu()
            z_flat = z_sp.reshape(1, -1)
            v_flat = v_sp.reshape(1, -1)

            z_pca = (z_flat - pca_mean) @ pca_comp.T
            v_pca = (v_flat - pca_mean) @ pca_comp.T
            dit_e = hook_outputs.get('dit_early')
            dit_m = hook_outputs.get('dit_mid')
            e_pca = ((dit_e - early_mean) @ early_comp.T
                     if dit_e is not None else torch.zeros(1, PCA_DIM))
            m_pca = ((dit_m - mid_mean) @ mid_comp.T
                     if dit_m is not None else torch.zeros(1, PCA_DIM))

            t_t = torch.tensor([sigma])
            s_inp = {
                'z_t': z_pca, 'v_pred': v_pca, 't': t_t,
                'noise_rate': t_t.unsqueeze(1),
                'signal_rate': (1.0 - t_t).unsqueeze(1),
                'dit_early': e_pca, 'dit_mid': m_pca,
            }
            with torch.no_grad():
                f = strategy(s_inp)
            f_flat = torch.cat([f[:, :, i] for i in range(f.shape[2])], dim=1).float()
            f_std = (f_flat - feat_mu) / feat_std
            x0_ev_pca = (f_std @ W_ridge).float()

            x0_ev_full = x0_ev_pca @ pca_comp + pca_mean
            x0_ddim_flat = z_flat - sigma * v_flat
            x0_ddim_proj = ((x0_ddim_flat - pca_mean) @ pca_comp.T) @ pca_comp + pca_mean
            x0_hybrid = x0_ev_full + (x0_ddim_flat - x0_ddim_proj)

            v_evolved = (z_flat - x0_hybrid) / max(sigma, 1e-6)
            v_packed = FluxPipeline._pack_latents(
                v_evolved.reshape(1, n_channels, latent_h, latent_w)
                .to(model_output.dtype).to(model_output.device),
                1, n_channels, latent_h, latent_w)
            model_output = v_packed

        hook_outputs.clear()
        counter[0] += 1
        return orig_step(model_output, timestep, sample, *a, **kw)

    pipe.scheduler.step = evolved_step

    print(f"Generating with {args.n_steps} steps (vs 4 standard)...")
    gen = torch.Generator(args.device).manual_seed(args.seed)
    img = pipe(
        prompt=args.prompt, num_inference_steps=args.n_steps, guidance_scale=0.0,
        generator=gen, height=args.height, width=args.width,
    ).images[0]
    img.save(args.output)
    print(f"Saved to {args.output}")

    for h in handles:
        h.remove()


if __name__ == '__main__':
    main()
