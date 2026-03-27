#!/usr/bin/env python3
"""
Cache Flux.1-schnell diffusion trajectories + intermediate DiT features
for the multi-feature update module.

Supports parallel sharding across multiple GPUs:
    python cache_trajectories.py --shard_id 0 --n_shards 4 --device cuda:0 &
    python cache_trajectories.py --shard_id 1 --n_shards 4 --device cuda:1 &
    python cache_trajectories.py --shard_id 2 --n_shards 4 --device cuda:2 &
    python cache_trajectories.py --shard_id 3 --n_shards 4 --device cuda:3 &
    wait
    python cache_trajectories.py --merge_shards

Flow matching:  x_t = (1-t)*x_0 + t*noise   (t in [0,1])
Velocity:       v = noise - x_0
Reconstruction: x_0 = x_t - t*v_pred          (baseline for evolution to beat)
"""

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def compute_pca(X: torch.Tensor, n_components: int, label: str = ""):
    """Fit PCA on (N, D) data via randomized SVD for large D."""
    mean = X.mean(dim=0)
    X_centered = X - mean
    N, D = X_centered.shape
    prefix = f"  PCA [{label}]" if label else "  PCA"

    if D > 4096 or (N < D and D > 2048):
        print(f"{prefix}: randomized SVD for D={D} ...")
        q = min(n_components + 10, N, D)
        U, S, V = torch.pca_lowrank(X_centered.float(), q=q)
        components = V[:, :n_components].T
        total_var = (X_centered.float() ** 2).sum()
        explained_var = (S[:n_components] ** 2).sum() / total_var
    else:
        U, S, Vt = torch.linalg.svd(X_centered, full_matrices=False)
        components = Vt[:n_components]
        explained_var = (S[:n_components] ** 2).sum() / (S ** 2).sum()

    print(f"{prefix}: {D} -> {n_components} components, "
          f"explains {explained_var:.4f} of variance")
    return components.double(), mean, float(explained_var.item())


def run_shard(args):
    """Run one shard: generate clean latents, cache raw tensors (no PCA)."""
    shard_id = args.shard_id
    n_shards = args.n_shards
    device = torch.device(args.device)
    dtype = torch.bfloat16

    imgs_per_shard = args.n_images // n_shards
    img_offset = shard_id * imgs_per_shard
    if shard_id == n_shards - 1:
        imgs_per_shard = args.n_images - img_offset
    n_imgs = imgs_per_shard

    shard_dir = os.path.join(args.outdir, f"shard_{shard_id}")
    os.makedirs(shard_dir, exist_ok=True)

    tag = f"[shard {shard_id}/{n_shards} | GPU {args.device}]"
    print(f"{tag} Images {img_offset}..{img_offset + n_imgs - 1} ({n_imgs} images)")

    from diffusers import FluxPipeline
    print(f"{tag} Loading {args.model_id} ...")
    pipe = FluxPipeline.from_pretrained(args.model_id, torch_dtype=dtype)
    pipe.to(device)

    transformer = pipe.transformer
    vae = pipe.vae
    vae_sf = pipe.vae_scale_factor
    latent_h = args.height // vae_sf
    latent_w = args.width // vae_sf
    n_channels = transformer.config.in_channels // 4

    n_double = len(transformer.transformer_blocks)
    n_single = len(transformer.single_transformer_blocks)
    hook_outputs = {}

    def make_hook(name):
        def hook_fn(module, inp, output):
            if isinstance(output, tuple):
                out = output[1]
            else:
                out = output
            hook_outputs[name] = out.float().mean(dim=1).detach().cpu()
        return hook_fn

    handles = [
        transformer.transformer_blocks[min(4, n_double - 1)]
            .register_forward_hook(make_hook('dit_early')),
        transformer.transformer_blocks[-1]
            .register_forward_hook(make_hook('dit_mid')),
        transformer.single_transformer_blocks[min(19, n_single - 1)]
            .register_forward_hook(make_hook('dit_late')),
    ]

    all_z_t, all_v_pred, all_x0, all_t = [], [], [], []
    all_early, all_mid, all_late = [], [], []

    orig_step = pipe.scheduler.step
    captured = {'counter': 0}

    def patched_step(model_output, timestep, sample, *args, **kwargs):
        sigma = float(pipe.scheduler.sigmas[captured['counter']])

        z_spatial = FluxPipeline._unpack_latents(
            sample.detach().float(), args[0] if args else args.height,
            args[1] if len(args) > 1 else args.width, vae_sf).cpu()
        v_spatial = FluxPipeline._unpack_latents(
            model_output.detach().float(), args[0] if args else args.height,
            args[1] if len(args) > 1 else args.width, vae_sf).cpu()

        all_z_t.append(z_spatial.reshape(1, -1))
        all_v_pred.append(v_spatial.reshape(1, -1))
        all_t.append(sigma)

        if 'dit_early' in hook_outputs:
            all_early.append(hook_outputs['dit_early'])
        if 'dit_mid' in hook_outputs:
            all_mid.append(hook_outputs['dit_mid'])
        if 'dit_late' in hook_outputs:
            all_late.append(hook_outputs['dit_late'])

        hook_outputs.clear()
        captured['counter'] += 1
        return orig_step(model_output, timestep, sample, **kwargs)

    pipe.scheduler.step = patched_step

    gen = torch.Generator(device).manual_seed(42 + shard_id)

    prompts = [
        "A majestic snow leopard resting on a rocky mountain ledge at sunset",
        "An astronaut floating in space with Earth reflected in their visor",
        "A cozy Japanese tea house in autumn with red maple leaves falling",
        "A futuristic cityscape at night with neon lights and flying cars",
    ]

    for i in range(n_imgs):
        prompt = prompts[i % len(prompts)]
        captured['counter'] = 0
        hook_outputs.clear()

        result = pipe(
            prompt=prompt, num_inference_steps=4, guidance_scale=0.0,
            generator=gen, height=args.height, width=args.width,
        )
        x0_latent = pipe._unpack_latents(
            result.images[0] if hasattr(result, 'latents') else None,
            args.height, args.width, vae_sf)

        if (i + 1) % 10 == 0:
            print(f"{tag} {i+1}/{n_imgs}")

    print(f"{tag} Saving {len(all_z_t)} trajectory points to {shard_dir}")
    torch.save(torch.cat(all_z_t, dim=0), os.path.join(shard_dir, 'z_t_raw.pt'))
    torch.save(torch.cat(all_v_pred, dim=0), os.path.join(shard_dir, 'v_pred_raw.pt'))
    torch.save(torch.tensor(all_t), os.path.join(shard_dir, 'timesteps.pt'))
    if all_early:
        torch.save(torch.cat(all_early, dim=0), os.path.join(shard_dir, 'dit_early_raw.pt'))
    if all_mid:
        torch.save(torch.cat(all_mid, dim=0), os.path.join(shard_dir, 'dit_mid_raw.pt'))
    if all_late:
        torch.save(torch.cat(all_late, dim=0), os.path.join(shard_dir, 'dit_late_raw.pt'))

    for h in handles:
        h.remove()
    pipe.scheduler.step = orig_step
    print(f"{tag} Done")


def merge_and_pca(args):
    """Merge shards and run PCA."""
    outdir = Path(args.outdir)
    shards = sorted(outdir.glob("shard_*"))
    print(f"Merging {len(shards)} shards from {outdir}")

    all_z_t, all_v, all_t = [], [], []
    all_early, all_mid, all_late = [], [], []

    for s in shards:
        all_z_t.append(torch.load(s / 'z_t_raw.pt', map_location='cpu', weights_only=True))
        all_v.append(torch.load(s / 'v_pred_raw.pt', map_location='cpu', weights_only=True))
        all_t.append(torch.load(s / 'timesteps.pt', map_location='cpu', weights_only=True))
        for name, lst in [('dit_early', all_early), ('dit_mid', all_mid), ('dit_late', all_late)]:
            p = s / f'{name}_raw.pt'
            if p.exists():
                lst.append(torch.load(p, map_location='cpu', weights_only=True))

    z_t = torch.cat(all_z_t, dim=0).float()
    v_pred = torch.cat(all_v, dim=0).float()
    timesteps = torch.cat(all_t, dim=0).float()
    N = z_t.shape[0]
    D = z_t.shape[1]
    print(f"Total: {N} points, D={D}")

    x0 = z_t - timesteps.unsqueeze(1) * v_pred

    pca_dim = args.pca_dim
    comp, mean, ev = compute_pca(x0, pca_dim, "latent")
    torch.save(comp.float(), outdir / 'pca_components.pt')
    torch.save(mean.float(), outdir / 'pca_mean.pt')

    z_t_pca = ((z_t - mean) @ comp.T.float()).float()
    v_pca = ((v_pred - mean) @ comp.T.float()).float()
    x0_pca = ((x0 - mean) @ comp.T.float()).float()
    torch.save(z_t_pca, outdir / 'z_t_pca.pt')
    torch.save(v_pca, outdir / 'v_pred_pca.pt')
    torch.save(x0_pca, outdir / 'x0_pca.pt')
    torch.save(timesteps, outdir / 'timesteps.pt')

    for name, data_list in [('dit_early', all_early), ('dit_mid', all_mid), ('dit_late', all_late)]:
        if not data_list:
            continue
        feat = torch.cat(data_list, dim=0).float()
        fc, fm, fev = compute_pca(feat, pca_dim, name)
        torch.save(fc.float(), outdir / f'{name}_pca_components.pt')
        torch.save(fm.float(), outdir / f'{name}_pca_mean.pt')
        feat_pca = ((feat - fm) @ fc.T.float()).float()
        torch.save(feat_pca, outdir / f'{name}_pca.pt')

    baseline_x0 = z_t_pca - timesteps.unsqueeze(1) * v_pca
    ss_res = ((x0_pca - baseline_x0) ** 2).sum()
    ss_tot = ((x0_pca - x0_pca.mean(0)) ** 2).sum()
    baseline_ev = 1 - ss_res / ss_tot

    metadata = {
        'model': args.model_id,
        'n_samples': N,
        'latent_dim': D,
        'pca_dim': pca_dim,
        'baseline_ev': float(baseline_ev),
    }
    with open(outdir / 'metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"PCA done. Baseline EV = {baseline_ev:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Cache Flux trajectories for evolved sampler")
    parser.add_argument('--outdir', type=str, default='./cached_trajectories')
    parser.add_argument('--model_id', type=str, default='black-forest-labs/FLUX.1-schnell')
    parser.add_argument('--n_images', type=int, default=500)
    parser.add_argument('--height', type=int, default=1024)
    parser.add_argument('--width', type=int, default=1024)
    parser.add_argument('--pca_dim', type=int, default=256)
    parser.add_argument('--shard_id', type=int, default=0)
    parser.add_argument('--n_shards', type=int, default=1)
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--merge_shards', action='store_true')
    args = parser.parse_args()

    if args.merge_shards:
        merge_and_pca(args)
    else:
        run_shard(args)


if __name__ == '__main__':
    main()
