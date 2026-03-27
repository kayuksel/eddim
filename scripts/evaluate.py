#!/usr/bin/env python3
"""
Evaluate the discovered multi-feature module on Flux.1 Schnell.

Generates images at multiple step counts (DDIM baseline and evolved),
computes FID against a 4-step reference, and creates comparison figures.

Usage:
    python evaluate.py --cache_dir ./cached_trajectories \
                       --checkpoint_dir ../checkpoints \
                       --device cuda:0 --n_images 64
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_pca_state(cache_dir):
    d = dict(map_location='cpu', weights_only=True)
    return {
        'pca_comp': torch.load(os.path.join(cache_dir, 'pca_components.pt'), **d),
        'pca_mean': torch.load(os.path.join(cache_dir, 'pca_mean.pt'), **d),
        'mid_comp': torch.load(os.path.join(cache_dir, 'dit_mid_pca_components.pt'), **d),
        'mid_mean': torch.load(os.path.join(cache_dir, 'dit_mid_pca_mean.pt'), **d),
        'early_comp': torch.load(os.path.join(cache_dir, 'dit_early_pca_components.pt'), **d),
        'early_mean': torch.load(os.path.join(cache_dir, 'dit_early_pca_mean.pt'), **d),
    }


def pca_project(X, comp, mean):
    return (X - mean) @ comp.T


def pca_inverse(X_pca, comp, mean):
    return X_pca @ comp + mean


def compute_evolved_features(z_t_pca, v_pca, t_val, strategy):
    """Run the BestStrategy module on PCA inputs."""
    noise_rate = t_val.unsqueeze(1) if t_val.dim() == 1 else t_val
    inp = {
        'z_t': z_t_pca,
        'v_pred': v_pca,
        't': t_val,
        'noise_rate': noise_rate,
        'signal_rate': (1.0 - noise_rate),
    }
    return inp


def ridge_solve(U, S, Vt, Y, alpha):
    d = S / (S ** 2 + alpha)
    return Vt.T @ (d.unsqueeze(1) * (U.T @ Y))


def fit_ridge(Phi, Y):
    alphas = torch.logspace(-4, 4, 17, device='cpu').double()
    Phi_d = Phi.double().cpu()
    Y_d = Y.double().cpu()
    U, S, Vt = torch.linalg.svd(Phi_d, full_matrices=False)
    S2 = S ** 2
    best_mse, best_alpha = float('inf'), alphas[0]
    for alpha in alphas:
        h_diag = (U ** 2) @ (S2 / (S2 + alpha))
        h_diag = h_diag.clamp(max=1.0 - 1e-12)
        W = ridge_solve(U, S, Vt, Y_d, alpha)
        E = Y_d - Phi_d @ W
        loo_res = E / (1.0 - h_diag).unsqueeze(1)
        loo_mse = (loo_res ** 2).sum(dim=1).mean().item()
        if loo_mse < best_mse:
            best_mse = loo_mse
            best_alpha = alpha
    W = ridge_solve(U, S, Vt, Y_d, best_alpha).float()
    return W, float(best_alpha)


def explained_variance(Y_true, Y_pred):
    ss_res = ((Y_true - Y_pred) ** 2).sum()
    ss_tot = ((Y_true - Y_true.mean(0)) ** 2).sum()
    return float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0


def main():
    parser = argparse.ArgumentParser(description="Evaluate evolved sampler on Flux.1 Schnell")
    parser.add_argument('--cache_dir', type=str, required=True,
                        help='Path to cached_trajectories (from cache_trajectories.py)')
    parser.add_argument('--checkpoint_dir', type=str, required=True,
                        help='Path to checkpoints/ folder with best_strategy_step.py + .pt')
    parser.add_argument('--output_dir', type=str, default='./eval_results')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--n_images', type=int, default=64)
    parser.add_argument('--height', type=int, default=512)
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--seed', type=int, default=777)
    args = parser.parse_args()

    PROMPTS = [
        "A majestic snow leopard resting on a rocky mountain ledge at sunset",
        "An astronaut floating in space with Earth reflected in their visor",
        "A cozy Japanese tea house in autumn with red maple leaves falling",
        "A futuristic cityscape at night with neon lights and flying cars",
        "A watercolor painting of sunflowers in a blue ceramic vase",
        "A close-up of a mechanical pocket watch with visible golden gears",
        "An underwater coral reef teeming with colorful tropical fish",
        "A medieval castle on a hilltop surrounded by morning fog",
        "A photorealistic red fox curled up sleeping in fresh snow",
        "A steampunk airship flying over Victorian London at dusk",
        "A bowl of ramen with steam rising, photographed from above",
        "A crystal clear mountain lake reflecting snow-capped peaks",
        "A golden retriever running through a field of lavender",
        "A neon-lit Tokyo street at night with rain reflections",
        "A vintage red telephone booth in a snowy London park",
        "A dramatic volcanic eruption under a starry sky",
        "A serene Buddhist temple with cherry blossoms at dawn",
        "A macro photograph of a dewdrop on a spider web",
        "A colorful hot air balloon festival over green valleys",
        "A cozy library with floor-to-ceiling bookshelves and warm light",
        "A polar bear mother and cub walking across arctic ice",
        "A cyberpunk motorcycle parked in a neon alley",
        "A Monet-style oil painting of water lilies in a pond",
        "A professional food photo of a chocolate lava cake",
        "A lighthouse on a rocky cliff during a dramatic storm",
        "A hummingbird hovering near a bright red flower",
        "A modern minimalist living room with floor-to-ceiling windows",
        "A Viking longship sailing through a fjord at dawn",
        "A close-up of a tiger's face with intense amber eyes",
        "A magical enchanted forest with glowing mushrooms at night",
        "A vintage Porsche 911 on a winding mountain road",
        "An old stone bridge over a misty river in autumn",
        "A photorealistic bald eagle soaring over a mountain range",
        "A traditional Italian piazza with a fountain at golden hour",
        "A surreal Salvador Dali inspired melting clock landscape",
        "A professional macro photo of a blue morpho butterfly",
        "A rustic wooden cabin in a snowy pine forest at dusk",
        "A vibrant Indian marketplace with colorful spices and textiles",
        "A sleek black panther walking through jungle mist",
        "A space station orbiting Earth with the Milky Way behind",
        "An art nouveau stained glass window with peacock motifs",
        "A professional photo of sushi arranged on a wooden board",
        "A dramatic aerial view of Niagara Falls at sunrise",
        "A detailed steampunk clockwork heart mechanism",
        "A peaceful Zen garden with raked sand and stone lanterns",
        "A retro 1950s American diner with chrome and neon signs",
        "A majestic blue whale breaching the ocean surface",
        "A fantasy dragon perched on a crystal mountain peak",
        "An impressionist painting of a Parisian cafe in the rain",
        "A close-up of raindrops on a bright red rose petal",
        "A futuristic Mars colony with biodomes and red landscape",
        "A professional portrait of an owl with piercing yellow eyes",
        "A Venetian carnival mask with gold and purple feathers",
        "A bioluminescent jellyfish floating in dark ocean depths",
        "A cozy treehouse with warm lights in an ancient oak tree",
        "A traditional Japanese wave painting in the style of Hokusai",
        "A professional photo of a glass of red wine by candlelight",
        "An aurora borealis over a frozen Scandinavian lake",
        "A hyperrealistic drawing of a human eye in extreme detail",
        "A Victorian greenhouse filled with exotic tropical plants",
        "A cute baby elephant playing in a muddy watering hole",
        "A cyberpunk samurai standing in neon rain at night",
        "A field of tulips in the Netherlands with a windmill",
        "An ancient Egyptian temple interior with hieroglyphics",
    ]

    os.makedirs(args.output_dir, exist_ok=True)

    # ================================================================
    # Phase 1: Load PCA + BestStrategy module, fit Ridge
    # ================================================================
    print("=" * 60)
    print("Phase 1: Loading PCA + fitting Ridge on training data")
    print("=" * 60)

    pca_state = load_pca_state(args.cache_dir)
    print(f"  PCA comp shape: {pca_state['pca_comp'].shape}")

    sys.path.insert(0, args.checkpoint_dir)
    from best_strategy_step import BestStrategy
    strategy = BestStrategy(
        globals_pt_path=os.path.join(args.checkpoint_dir, 'best_strategy_step_globals.pt'),
        load_pretrained_globals=True)
    strategy.eval()
    print(f"  Loaded BestStrategy module")

    d = dict(map_location='cpu', weights_only=True)
    z_t_pca = torch.load(os.path.join(args.cache_dir, 'z_t_pca.pt'), **d)
    v_pca = torch.load(os.path.join(args.cache_dir, 'v_pred_pca.pt'), **d)
    x0_pca = torch.load(os.path.join(args.cache_dir, 'x0_pca.pt'), **d)
    t_all = torch.load(os.path.join(args.cache_dir, 'timesteps.pt'), **d)
    mid_pca = torch.load(os.path.join(args.cache_dir, 'dit_mid_pca.pt'), **d)
    early_pca = torch.load(os.path.join(args.cache_dir, 'dit_early_pca.pt'), **d)

    N_train = z_t_pca.shape[0]
    PCA_DIM = z_t_pca.shape[1]
    print(f"  Training data: {N_train} points, PCA-{PCA_DIM}")

    noise_rate = t_all.unsqueeze(1)
    x0_flow = z_t_pca - noise_rate * v_pca
    baseline_ev = explained_variance(x0_pca, x0_flow)
    print(f"  Baseline flow EV: {baseline_ev:.4f}")

    with torch.no_grad():
        inp = {
            'z_t': z_t_pca, 'v_pred': v_pca,
            't': t_all, 'noise_rate': noise_rate,
            'signal_rate': 1.0 - noise_rate,
            'dit_early': early_pca, 'dit_mid': mid_pca,
        }
        feats = strategy(inp)
    feats_flat = torch.cat([feats[:, :, i] for i in range(feats.shape[2])], dim=1).float()

    feat_mu = feats_flat.mean(dim=0)
    feat_std = feats_flat.std(dim=0).clamp(min=1e-12)
    Phi_std = (feats_flat - feat_mu) / feat_std

    print("  Fitting Ridge (CPU, LOO-CV)...")
    W_ridge, best_alpha = fit_ridge(Phi_std, x0_pca)
    Y_hat = (Phi_std @ W_ridge).float()
    evolved_ev = explained_variance(x0_pca, Y_hat)
    print(f"  Ridge alpha: {best_alpha:.6f}")
    print(f"  Evolved EV: {evolved_ev:.4f}  (baseline: {baseline_ev:.4f})")

    del z_t_pca, v_pca, x0_pca, t_all, mid_pca, early_pca, feats, feats_flat, Phi_std, Y_hat
    gc.collect()

    ridge_state = {
        'W_ridge': W_ridge, 'feat_mu': feat_mu, 'feat_std': feat_std,
        'baseline_ev': baseline_ev, 'evolved_ev': evolved_ev,
    }

    # ================================================================
    # Phase 2: Generate images
    # ================================================================
    print(f"\n{'=' * 60}")
    print(f"Phase 2: Generating {args.n_images} images at {args.height}x{args.width}")
    print(f"{'=' * 60}")

    from diffusers import FluxPipeline

    pipe = FluxPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-schnell", torch_dtype=torch.bfloat16)
    pipe.to(args.device)

    transformer = pipe.transformer
    vae_sf = pipe.vae_scale_factor
    latent_h, latent_w = args.height // vae_sf, args.width // vae_sf
    n_channels = transformer.config.in_channels // 4

    n_double = len(transformer.transformer_blocks)
    n_single = len(transformer.single_transformer_blocks)
    hook_outputs = {}

    def make_hook(name):
        def hook_fn(module, inp, output):
            out = output[1] if isinstance(output, tuple) else output
            hook_outputs[name] = out.float().mean(dim=1).detach().cpu()
        return hook_fn

    hook_handles = [
        transformer.transformer_blocks[min(4, n_double - 1)]
            .register_forward_hook(make_hook('dit_early')),
        transformer.transformer_blocks[-1]
            .register_forward_hook(make_hook('dit_mid')),
    ]

    captured = {'counter': 0}
    orig_step = pipe.scheduler.step

    def patched_step(model_output, timestep, sample, *args_s, **kwargs):
        sigma = float(pipe.scheduler.sigmas[captured['counter']])
        captured['z_t'] = FluxPipeline._unpack_latents(
            sample.detach().float(), args.height, args.width, vae_sf).cpu()
        captured['v_pred'] = FluxPipeline._unpack_latents(
            model_output.detach().float(), args.height, args.width, vae_sf).cpu()
        captured['sigma'] = sigma
        captured['t'] = sigma
        if 'dit_early' in hook_outputs:
            captured['dit_early'] = hook_outputs['dit_early']
        if 'dit_mid' in hook_outputs:
            captured['dit_mid'] = hook_outputs['dit_mid']
        hook_outputs.clear()
        captured['counter'] += 1
        return orig_step(model_output, timestep, sample, *args_s, **kwargs)

    pipe.scheduler.step = patched_step

    def evolved_x0_from_captured(cap):
        z_flat = cap['z_t'].reshape(1, -1)
        v_flat = cap['v_pred'].reshape(1, -1)
        t_val = cap['t']

        z_pca = pca_project(z_flat, pca_state['pca_comp'], pca_state['pca_mean'])
        v_p = pca_project(v_flat, pca_state['pca_comp'], pca_state['pca_mean'])
        mid_p = (pca_project(cap.get('dit_mid'), pca_state['mid_comp'], pca_state['mid_mean'])
                 if cap.get('dit_mid') is not None else torch.zeros(1, PCA_DIM))
        early_p = (pca_project(cap.get('dit_early'), pca_state['early_comp'], pca_state['early_mean'])
                   if cap.get('dit_early') is not None else torch.zeros(1, PCA_DIM))

        t_tensor = torch.tensor([t_val])
        inp = {
            'z_t': z_pca, 'v_pred': v_p,
            't': t_tensor, 'noise_rate': t_tensor.unsqueeze(1),
            'signal_rate': (1.0 - t_tensor).unsqueeze(1),
            'dit_early': early_p, 'dit_mid': mid_p,
        }
        with torch.no_grad():
            feats = strategy(inp)
        phi = torch.cat([feats[:, :, i] for i in range(feats.shape[2])], dim=1).float()
        phi_std = (phi - ridge_state['feat_mu']) / ridge_state['feat_std']
        x0_evolved_pca = (phi_std @ ridge_state['W_ridge']).float()

        x0_evolved_full = pca_inverse(x0_evolved_pca, pca_state['pca_comp'], pca_state['pca_mean'])
        x0_ddim_flat = z_flat - t_val * v_flat
        x0_ddim_proj = pca_inverse(
            pca_project(x0_ddim_flat, pca_state['pca_comp'], pca_state['pca_mean']),
            pca_state['pca_comp'], pca_state['pca_mean'])
        return x0_evolved_full + (x0_ddim_flat - x0_ddim_proj)

    def generate_set(n_steps, label, use_evolved=False):
        sub_dir = os.path.join(args.output_dir, label)
        os.makedirs(sub_dir, exist_ok=True)
        print(f"\n  --- {label} ---")

        def make_step_fn():
            counter = [0]
            def step_fn(model_output, timestep, sample, *a, **kw):
                sigma = float(pipe.scheduler.sigmas[counter[0]])
                z_sp = FluxPipeline._unpack_latents(
                    sample.detach().float(), args.height, args.width, vae_sf).cpu()
                v_sp = FluxPipeline._unpack_latents(
                    model_output.detach().float(), args.height, args.width, vae_sf).cpu()
                step_info = {
                    'z_t': z_sp, 'v_pred': v_sp, 'sigma': sigma, 't': sigma,
                    'dit_early': hook_outputs.get('dit_early'),
                    'dit_mid': hook_outputs.get('dit_mid'),
                }
                hook_outputs.clear()

                if use_evolved and 0.02 <= sigma <= 0.98:
                    x0_evol = evolved_x0_from_captured(step_info)
                    z_flat = z_sp.reshape(1, -1)
                    v_evolved = (z_flat - x0_evol) / max(sigma, 1e-6)
                    v_packed = FluxPipeline._pack_latents(
                        v_evolved.reshape(1, n_channels, latent_h, latent_w)
                        .to(model_output.dtype).to(model_output.device),
                        1, n_channels, latent_h, latent_w)
                    model_output = v_packed

                counter[0] += 1
                return orig_step(model_output, timestep, sample, *a, **kw)
            return step_fn

        t0 = time.time()
        gen = torch.Generator(args.device).manual_seed(args.seed)
        for i in range(args.n_images):
            prompt = PROMPTS[i % len(PROMPTS)]
            hook_outputs.clear()
            pipe.scheduler.step = make_step_fn() if use_evolved else patched_step
            if not use_evolved:
                captured['counter'] = 0
            img = pipe(
                prompt=prompt, num_inference_steps=n_steps, guidance_scale=0.0,
                generator=gen, height=args.height, width=args.width,
            ).images[0]
            img.save(os.path.join(sub_dir, f'{i:03d}.png'))
            if (i + 1) % 16 == 0:
                print(f"    {i + 1}/{args.n_images}")
        print(f"  Done in {time.time() - t0:.0f}s")

    generate_set(4, '4step')
    generate_set(2, '2step_ddim')
    generate_set(3, '3step_ddim')
    generate_set(2, '2step_evolved', use_evolved=True)
    generate_set(3, '3step_evolved', use_evolved=True)

    for h in hook_handles:
        h.remove()
    del pipe, transformer
    gc.collect()
    torch.cuda.empty_cache()

    # ================================================================
    # Phase 3: Compute FID
    # ================================================================
    print(f"\n{'=' * 60}")
    print("Phase 3: Computing FID")
    print(f"{'=' * 60}")

    from cleanfid import fid

    dir_4 = os.path.join(args.output_dir, '4step')
    methods = [
        ('2step_ddim', '2-step DDIM'),
        ('3step_ddim', '3-step DDIM'),
        ('2step_evolved', '2-step Evolved'),
        ('3step_evolved', '3-step Evolved'),
    ]

    fid_results = {}
    for folder, name in methods:
        d_path = os.path.join(args.output_dir, folder)
        if os.path.isdir(d_path) and len(os.listdir(d_path)) > 0:
            f_val = fid.compute_fid(d_path, dir_4, mode="clean", num_workers=4)
            fid_results[folder] = f_val
            print(f"  FID({name} vs 4-step): {f_val:.2f}")

    results = {
        'n_images': args.n_images,
        'resolution': f'{args.height}x{args.width}',
        'baseline_ev': ridge_state['baseline_ev'],
        'evolved_ev': ridge_state['evolved_ev'],
        'fid': fid_results,
    }
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'=' * 60}")
    print("RESULTS SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Baseline flow EV: {ridge_state['baseline_ev']:.4f}")
    print(f"  Evolved EV:       {ridge_state['evolved_ev']:.4f}")
    for folder, name in methods:
        if folder in fid_results:
            print(f"  FID ({name:20s} vs 4-step): {fid_results[folder]:.2f}")


if __name__ == '__main__':
    main()
