# Copyright (c) 2026 Graphics Group @ Università della Svizzera italiana (USI)
# https://www.pdf.inf.usi.ch/
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Render gabor-field assets.

Auto-detects the asset structure and supports:
- tomography / multiple-scattering rendering
- Gaussian / Laplacian pyramid rendering
- benchmarking mode

A turntable / rotating-envmap video is available via the ``video`` subcommand
(``python -m gfields.render video <asset> ...``); camera helpers come from
``gfields.cameras`` and pipeline / integrator helpers from ``gfields.rendering``
"""
import argparse
import gc
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from tqdm import tqdm

import mitsuba as mi
mi.set_variant('cuda_ad_rgb')
import drjit as dr
import gfields as vp

from gfields.training.adaptive import (
    clamp_extents as compute_adaptive_extent_per_primitive,
    refine_level_arrays,
    DEFAULT_REFINE_PRUNE_THRESHOLD as ADAPTIVE_REFINE_DEFAULT,
)
from gfields.rendering.pipeline import (
    AssetInfo,
    apply_asset_render_defaults,
    create_environment_config,
    create_integrator_config,
    detect_asset_info,
    envmap_to_world_transform,
    get_asset_name,
    load_pyramid_level,
    load_steerable_asset,
)
from gfields.io import is_steerable_asset
from gfields.cameras import create_cameras

ADAPTIVE_EXTENT_AVAILABLE = True

np.random.seed(0)


def _level_primitive_subset(asset_info: AssetInfo, level: int, args):
    """Boolean keep-index (or None) for one level's ``load_pyramid_level`` call.

    Combines a render-time ``--refine`` prune mask (``asset_info.prune_masks``)
    with an explicit ``--primitive_subset`` head slice. Returns ``None`` when
    neither is active, so the default all-primitives path is unchanged.
    """
    mask = asset_info.prune_masks.get(level)
    if args.primitive_subset is not None:
        n = asset_info.num_primitives[level]
        head = np.zeros(n, dtype=bool)
        head[:int(args.primitive_subset)] = True
        mask = head if mask is None else (mask & head)
    return mask

# =============================================================================
# Output Path Utilities
# =============================================================================

def build_flags_summary(args, render_mode: str, scattering_mode: str) -> str:
    """Short, readable folder name summarising the render settings.

    Examples::

        tomography_spp1                 # the plain default
        ms_stochastic_spp64             # multiple scattering, stochastic, 64 spp
        gauss_pyr_tomography_spp8       # Gaussian-pyramid render
        tomography_spp1_refine          # with --refine

    The asset name is a separate path component, so it is not repeated here.
    """
    tokens: List[str] = []
    mode_token = {
        'full': None,  # the common case -> keep the folder short
        'gaussian_pyr': 'gauss_pyr',
        'laplacian_pyr': 'lap_pyr',
        'steerable': 'steerable',
    }.get(render_mode, render_mode)
    if mode_token:
        tokens.append(mode_token)
    tokens.append('ms' if scattering_mode == 'multi' else 'tomography')
    if getattr(args, 'use_fgc_lut', False):
        source = 'fit_lut' if args.fgc_lut_file else 'fgc_lut'
        sampling = 'tracking' if args.fgc_lut_sampling == 'tracking' else f'step{args.fgc_lut_step:g}'
        tokens.append(f'{source}_xz{args.fgc_lut_xz_res}_y{args.fgc_lut_y_res}_{sampling}')
        if args.use_fgc_bvh:
            tokens.append('bvh')
    if getattr(args, 'stochastic_sampling', False):
        tokens.append('stochastic')
    if getattr(args, 'use_fgc_planar_coverage', False):
        tokens.append('fgc_planar_coverage')
    if getattr(args, 'use_fgc_factor_mesh', False):
        tokens.append('fgc_factor_mesh')
    if getattr(args, 'use_fgc_delta_tracking', False):
        tokens.append('delta_tracking')
    if getattr(args, 'use_fgc_mixture_sampling', False):
        tokens.append('mixture_sampling')
    tokens.append(f'spp{args.spp}')
    if getattr(args, 'refine', False):
        tokens.append('refine')
    elif getattr(args, 'adaptive_extent', False):
        tokens.append('ae')
    extra = str(getattr(args, 'path_add', '') or '').strip()
    if extra:
        tokens.append(extra.replace(' ', '-'))
    return '_'.join(tokens)


@dataclass
class OutputConfig:
    """Where renders are written: ``<base_dir>/<asset_name>/<flags_summary>/``."""
    base_dir: str
    asset_name: str
    flags_summary: str  # compact render-settings tag, see build_flags_summary

    @property
    def experiment_dir(self) -> str:
        """Per-render output directory: ``output/<asset>/<flags summary>``."""
        return os.path.join(self.base_dir, self.asset_name, self.flags_summary)

    def get_frame_path(self,
                       frame_idx: int = 0,
                       cam_idx: Optional[int] = None,
                       level_idx: Optional[int] = None,
                       suffix: str = "") -> str:
        """Path for one rendered image inside :attr:`experiment_dir`.

        A plain single render is just ``render.exr``. A run that emits several
        images at once (all cameras, pyramid levels, benchmark frames) adds the
        minimal disambiguator it needs (``render_cam05.exr``,
        ``render_level2.exr``, ...). Re-rendering the same settings overwrites
        the file on purpose -- keeping earlier renders is left to the user.
        """
        parts: List[str] = ["render"]
        if level_idx is not None:
            parts.append(f"level{level_idx}")
        if cam_idx is not None:
            parts.append(f"cam{str(cam_idx).zfill(2)}")
        if frame_idx > 0:
            parts.append(f"frame{str(frame_idx).zfill(4)}")
        if suffix:
            parts.append(suffix)
        filename = "_".join(parts) + ".exr"
        return os.path.join(self.experiment_dir, filename)


# =============================================================================
# Rendering Functions
# =============================================================================

def render_single_frame(scene, camera, spp: int, seed: int = 0):
    """Render a single frame with benchmarking."""
    
    with vp.benchmark.single_run('Rendering'):
        return mi.render(scene, sensor=camera, spp=spp, seed=seed)


# =============================================================================
# Main Script
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='Render Volumetric Primitives asset for paper figures'
    )
    
    # Asset path
    parser.add_argument('asset', type=str, nargs='?', default=None,
                        help='Path to the optimized asset directory')
    
    # Rendering mode
    parser.add_argument('--render_pyramid_gaussian', action='store_true',
                        help='Render Gaussian pyramid of the asset')
    parser.add_argument('--render_pyramid_laplacian', action='store_true',
                        help='Render Laplacian pyramid of the asset')
    parser.add_argument('--use_columns_representation', action='store_true', help='Read compact column PLY; variable column counts use per-primitive geometry')
    parser.add_argument('--use_factorized_columns_representation', action='store_true', help='Read compact FGC PLY and expand into per-Gaussian geometry')
    parser.add_argument('--use_fgc_bvh', action='store_true', help='Use one analytic BVH bound per FGC group')
    parser.add_argument('--use_fgc_xz_bvh', action='store_true', help='Use one analytic BVH bound per FGC XZ factor')
    parser.add_argument('--use_fgc_planar_coverage', action='store_true', help='Use hardware XZ triangles for FGC point coverage')
    parser.add_argument('--no_fgc_planar_coverage', action='store_true', help='Use ordinary per-Gaussian point coverage with FGC mesh boxes')
    parser.add_argument('--use_fgc_factor_mesh', action='store_true', help='Use a triangle-mesh bounding box per FGC XZ Gaussian for free flight and shadows')
    parser.add_argument('--use_fgc_delta_tracking', action='store_true', help='Use XZ Gaussian proposals for FGC mesh free-flight sampling')
    parser.add_argument('--use_fgc_mixture_sampling', action='store_true', help='Sample one summed optical depth per FGC mesh box')
    parser.add_argument('--use_fgc_grid_sampling', action='store_true', help='Sample free flight with a 4x4 FGC XZ grid and finite Gaussian supports')
    parser.add_argument('--use_fgc_lut', action='store_true', help='Render FGC transmittance or multiple scattering using baked XZ and Y textures')
    parser.add_argument('--fgc_lut_file', type=Path, help='Use a directly fitted .npz texture archive instead of baking the FGC asset')
    parser.add_argument('--fgc_lut_xz_res', type=int, default=64, help='Texture resolution on each XZ axis per FGC group')
    parser.add_argument('--fgc_lut_y_res', type=int, default=128, help='Texture resolution along Y per FGC group')
    parser.add_argument('--fgc_lut_sampling', choices=('tracking', 'marching'), default='tracking',
                        help='FGC LUT sampling mode (default: delta/ratio tracking)')
    parser.add_argument('--fgc_lut_step', type=float, default=0.005, help='Maximum step in world units for FGC LUT marching')
    parser.add_argument('--multiple_scattering', action='store_true',
                        help='Enable multiple scattering rendering')
    parser.add_argument('--no_nee', action='store_true',
                        help='Disable next-event estimation in multiple-scattering rendering')
    parser.add_argument('--stochastic_sampling', action='store_true',
                        help='Use the gfields_prb_stochastic integrator '
                             '(decomposition-tracking distance sampling; '
                             'multiple-scattering mode only)')
    parser.add_argument('--nee_transmittance', type=str, default='analytic',
                        choices=['stochastic', 'analytic'],
                        help='Shadow-ray transmittance estimator of '
                             '--stochastic_sampling (analytic: deterministic '
                             'optical-depth traversal, best at equal '
                             'variance; stochastic: per-primitive Bernoulli '
                             'tests)')
    parser.add_argument('--use_anyhit_sampling', action='store_true',
                        help='Opt into any-hit distance sampling for '
                             '--stochastic_sampling (validated but currently '
                             'slower than the hit walk; NEE any-hit is on by '
                             'default regardless -- prb_stochastic.md §5)')
    parser.add_argument('--no_anyhit', action='store_true',
                        help='Disable the --stochastic_sampling NEE any-hit '
                             'fast path (on by default) and fall back to the '
                             'sequential shadow-ray walk')
    parser.add_argument('--residual_weight_clamp', type=float, default=None,
                        help='Cap the --stochastic_sampling envelope '
                             'delta-tracking null-weight amplification '
                             '(plugin default: 1.0)')
    parser.add_argument('--use_anyhit', action='store_true',
                        help='Tomography mode: render the primal pass with a '
                             'single OptiX any-hit traversal instead of the '
                             'sequential walk (adjoint pass unaffected)')
    parser.add_argument('--use_kernel_freeze', action='store_true',
                        help='Tomography mode: enable the integrator\'s '
                             'internal @dr.freeze for faster frozen replay')
    parser.add_argument('--render_all_cams', action='store_true',
                        help='Render from all cameras')
    parser.add_argument('--max_level', type=int, default=-1,
                        help='Maximum pyramid level to render (-1 for all levels)')
    
    # Camera settings
    parser.add_argument('--cam_index', type=int, default=11,
                        help='Camera index for single-camera rendering')
    parser.add_argument('--cam_count', type=int, default=16,
                        help='Number of cameras to generate')
    parser.add_argument('--cam_res_x', type=int, default=1200,
                        help='Camera resolution width')
    parser.add_argument('--cam_res_y', type=int, default=800,
                        help='Camera resolution height')
    parser.add_argument('--cam_scale', type=float, default=2.35,
                        help='Orthographic only: uniform scale on sensor to_world (larger = wider framing, less zoom)')
    parser.add_argument('--cam_distance', type=float, default=28.0,
                        help='Camera distance from origin (asset / steerable modes; single-kernel uses a fixed closer distance)')
    parser.add_argument('--cam_fov', type=float, default=25.0,
                        help='Perspective only: horizontal field of view in degrees (default ~normal lens; was 12.5 which is very telephoto)')
    parser.add_argument('--cam_elevation', type=float, default=None,
                        help='Fixed camera elevation in degrees: positive looks down from above (+Y), negative looks up from below. If omitted, each camera uses the original random elevation in [-45, 45].')
    parser.add_argument('--cam_azimuth_span', type=float, default=180.0,
                        help='Total azimuth span in degrees for generated cameras (default: 180; use 360 for a full orbit)')
    parser.add_argument('--use_perspective_cam', action='store_true',
                        help='Use perspective camera instead of default orthographic (see --cam_fov)')

    # Rendering parameters
    parser.add_argument('--spp', type=int, default=1,
                        help='Samples per pixel')
    parser.add_argument('--albedo', type=float, default=None,
                        help='Albedo scale factor (uniform grey, multiplied into per-channel albedo)')
    parser.add_argument('--albedo_rgb', type=float, nargs=3, default=None,
                        metavar=('R', 'G', 'B'),
                        help='Per-primitive RGB albedo applied to all primitives '
                             '(takes precedence over --use_asset_albedo). Final albedo '
                             'in the path tracer is this RGB multiplied by --albedo.')
    parser.add_argument('--use_asset_albedo', action='store_true',
                        help='Load per-primitive albedo from albedo_pyr*.npy when present '
                             '(ignored if --albedo_rgb is set).')
    parser.add_argument('--kernel', type=str, default='gabor_gaussian_mixture',
                        help='Kernel type: gaussian, epanechnikov, gabor_gaussian_mixture')
    parser.add_argument('--variant', type=str, default='cuda_ad_rgb',
                        help='Mitsuba variant')
    parser.add_argument('--kernel_extent', type=float, default=3.0,
                        help='Default extent of the kernel (default: 3.0). Per-level extents from asset take precedence.')
    parser.add_argument('--asset_scale', type=float, default=1.0,
                        help='Uniform scale for primitive centers and semi-axes (scales) only; extent and sigma_t '
                             'unchanged. to_world on ellipsoidsmesh is PLY-only in this Mitsuba build, so scaling is '
                             'applied in buffers.')
    
    # Adaptive extent parameters (for on-the-fly computation)
    parser.add_argument('--adaptive_extent', '-ae', action='store_true',
                        help='Compute adaptive extents based on kernel contribution threshold (overrides asset extents)')
    parser.add_argument('--extent_threshold', type=float, default=1e-4,
                        help='Minimum kernel contribution at boundary for adaptive extent (default: 1e-4)')
    parser.add_argument('--min_extent', type=float, default=0.1,
                        help='Minimum extent value for adaptive extent (default: 0.1)')
    parser.add_argument('--envelope_only', action='store_true',
                        help='Ignore frequency term, use only Gaussian envelope for extent (treats Gabors like Gaussians)')

    # One-shot asset refinement before rendering (non-destructive): drop
    # negligible primitives and adaptively clamp the survivors' extents.
    parser.add_argument('--refine', '-R', action='store_true',
                        help='(experimental, off by default -- does not reliably improve results yet) Before '
                             'rendering, auto-prune low-density primitives and adaptively clamp per-primitive '
                             'extents (implies --adaptive_extent; pairs with --prune_threshold). Non-destructive: '
                             'the on-disk asset is untouched. Same math as train.py --post_refine.')
    parser.add_argument('--prune_threshold', type=float, default=None,
                        help='Peak-density cutoff for render-time pruning: drop primitives whose peak contribution '
                             'is below this. Enables pruning on its own; with --refine and left unset it defaults '
                             f'to {ADAPTIVE_REFINE_DEFAULT:g}.')
    parser.add_argument('--prune_include_frequency', action='store_true', default=True,
                        help='Include the Gabor frequency decay in the peak-density estimate used for pruning '
                             '(default: on).')
    parser.add_argument('--no_prune_include_frequency', dest='prune_include_frequency', action='store_false',
                        help='Estimate peak density from the Gaussian envelope only when pruning.')

    # Environment
    parser.add_argument('--envmap', type=str,
                        default='./data/envmaps/qwantani_dusk_2_1k.exr',
                        help='Path to environment map')
    parser.add_argument('--envmap_scale', type=float, default=1.0,
                        help='Environment map intensity scale')
    parser.add_argument('--envmap_rotation_x', type=float, default=0.0,
                        help='Rotation of environment map around X-axis in degrees (default: 0)')
    parser.add_argument('--envmap_rotation_y', type=float, default=135.0,
                        help='Y rotation in degrees (added to a 180° base). Tune to move the HDRI sun away from dominating directions; applies to static and rotating-lighting video.')
    parser.add_argument('--envmap_rotation_z', type=float, default=0.0,
                        help='Rotation of environment map around Z-axis in degrees (default: 0)')

    # Kernel parameters
    parser.add_argument('--opacity_scaler', type=float, default=1.0,
                        help='Opacity scaler for the kernel')
    
    # Path tracing parameters
    parser.add_argument('--max_depth', type=int, default=None,
                        help='Maximum path depth (-1 = unlimited tomography)')
    parser.add_argument('--stochastic_selection_criteria', type=str,
                        default='deterministic', help='Stochastic primitive selection')
    parser.add_argument('--stochastic_selection_criteria_nee', type=str,
                        default='deterministic', help='Stochastic selection for NEE')
    parser.add_argument('--power_law_beta', type=float, default=0.2,
                        help='Power law beta for selection')
    parser.add_argument('--power_law_beta_nee', type=float, default=0.75,
                        help='Power law beta for NEE selection')
    parser.add_argument('--rr_depth', type=int, default=None,
                        help='Russian roulette start depth (-1 to disable)')
    parser.add_argument('--rr_nee_depth', type=int, default=None,
                        help='Russian roulette depth for NEE')
    parser.add_argument('--max_overlaps', type=int, default=256,
                        help='Maximum primitive overlaps')
    parser.add_argument('--rr_depth_primitive', type=int, default=1024,
                        help='RR depth for primitive traversal')
    parser.add_argument('--max_depth_primitive', type=int, default=8192,
                        help='Maximum primitive traversal depth')
    parser.add_argument('--solver_type', type=str, default='bisection',
                        help='Solver type for volume rendering')
    parser.add_argument('--solver_max_iterations', type=int, default=None,
                        help='Maximum number of solver iterations')
    
    # Orientation selectivity (asset_encoding is auto-detected: 'simple' for pyramid, 'steerable' for steerable assets)
    parser.add_argument('--num_orientations', type=int, default=3,
                        help='Number of orientation bins (steerable mode only)')
    parser.add_argument('--orientation_selection', type=str, default='deterministic',
                        choices=['deterministic', 'threshold', 'importance', 'control_variate_threshold'],
                        help='Orientation selection mode for primary paths')
    parser.add_argument('--orientation_selection_nee', type=str, default='deterministic',
                        choices=['deterministic', 'threshold', 'importance', 'control_variate_threshold'],
                        help='Orientation selection mode for NEE')
    parser.add_argument('--orientation_threshold', type=float, default=0.8,
                        help='Alignment threshold for threshold-based orientation selection')
    parser.add_argument('--orientation_decay_rate', type=float, default=1.5,
                        help='Decay rate for importance-based orientation selection')
    parser.add_argument('--importance_mix_weight', type=float, default=0.5,
                        help='MIS mixing weight for importance sampling (0=uniform, 1=pure importance)')
    parser.add_argument('--bin_rotation', type=float, nargs=4, default=None,
                        metavar=('X', 'Y', 'Z', 'W'),
                        help='Quaternion [x,y,z,w] to rotate orientation bins (for rotated assets)')
    
    # Output settings
    parser.add_argument('--output', type=str, default='output',
                        help='Output path/prefix')
    parser.add_argument('--path_add', type=str, default='',
                        help='Additional path suffix')
    
    # Benchmarking
    parser.add_argument('--benchmark_run_count', type=int, default=0,
                        help='Number of benchmark runs (0 to disable)')
    parser.add_argument('--benchmark_dry_runs', type=int, default=1,
                        help='Number of dry benchmark runs (0 to disable)')

    # Testing
    parser.add_argument('--primitive_subset', type=int, default=None,
                        help='Number of primitives to render (first N primitives)')
    
    return parser.parse_args()


# ===========================================================================
# Video mode (folded from the former `render video` tool)
# ===========================================================================
# Env-map-lit sequence of a volumetric-primitive asset. Two motions:
#   turntable -- camera orbits the static asset under fixed env lighting.
#   envmap    -- camera fixed; the env map spins so the lighting sweeps.
# The scene is built once (sensor swapped / emitter to_world rewritten per
# frame), so kernels are reused across the sequence. Frames are written as EXR
# and optionally compiled to MP4 via ffmpeg.
# Run via `python -m gfields.render video <asset> [options]`.

def _video_parse_args() -> argparse.Namespace:
    from gfields.rendering.pipeline import MS_ALBEDO_DEFAULT
    from gfields._paths import REPO_ROOT as _REPO_ROOT
    default_envmap = (_REPO_ROOT / 'data' / 'envmaps'
                      / 'qwantani_dusk_2_1k.exr')
    p = argparse.ArgumentParser(
        prog='gfields.render video',
        description='Env-map-lit turntable / rotating-envmap video of an asset')
    p.add_argument('asset', help='Optimized asset directory (unified data/root.primitives_pyr*.ply layout)')
    p.add_argument('--use_columns_representation', action='store_true', help='Read compact column PLY; variable column counts use per-primitive geometry')
    p.add_argument('--use_factorized_columns_representation', action='store_true', help='Read compact FGC PLY and expand into per-Gaussian geometry')
    p.add_argument('--use_fgc_bvh', action='store_true', help='Use one analytic BVH bound per FGC group')
    p.add_argument('--use_fgc_xz_bvh', action='store_true', help='Use one analytic BVH bound per FGC XZ factor')
    p.add_argument('--use_fgc_grid_sampling', action='store_true', help='Sample free flight with a 4x4 FGC XZ grid and finite Gaussian supports')
    p.add_argument('--motion', choices=['turntable', 'envmap'],
                   default='turntable', help='Camera orbit or rotating env map')
    p.add_argument('--envmap', default=str(default_envmap),
                   help='Environment map (EXR/HDR)')
    p.add_argument('--envmap_scale', type=float, default=0.8)
    p.add_argument('--output', default='output',
                   help='Output root; frames + MP4 go to <output>/<asset>/video_<motion>_spp<N>/')
    p.add_argument('--spp', type=int, default=64)
    p.add_argument('--frames', type=int, default=120)
    p.add_argument('--framerate', type=float, default=30.0)
    p.add_argument('--resolution', type=int, default=720,
                   help='Square render resolution')
    p.add_argument('--fov', type=float, default=35.0)
    p.add_argument('--elevation', type=float, default=18.0,
                   help='Turntable camera elevation (degrees)')
    p.add_argument('--azimuth', type=float, default=30.0,
                   help='Fixed camera azimuth for --motion envmap (degrees)')
    p.add_argument('--distance', type=float, default=None,
                   help='Orbit radius; auto-framed from the asset AABB if unset')
    p.add_argument('--distance_scale', type=float, default=1.3,
                   help='Margin multiplier for the auto-framed orbit radius')
    p.add_argument('--max_depth', type=int, default=None)
    p.add_argument('--no_nee', action='store_true',
                   help='Disable next-event estimation')
    p.add_argument('--stochastic_sampling', action='store_true',
                   help='Use the gfields_prb_stochastic integrator '
                        '(decomposition-tracking distance sampling)')
    p.add_argument('--nee_transmittance', type=str, default='analytic',
                   choices=['stochastic', 'analytic'],
                   help='Shadow-ray transmittance estimator of '
                        '--stochastic_sampling')
    p.add_argument('--use_anyhit_sampling', action='store_true',
                   help='Opt into any-hit distance sampling for '
                        '--stochastic_sampling')
    p.add_argument('--no_anyhit', action='store_true',
                   help='Disable the --stochastic_sampling NEE any-hit fast '
                        'path (on by default)')
    p.add_argument('--residual_weight_clamp', type=float, default=None,
                   help='Cap the --stochastic_sampling envelope '
                        'delta-tracking null-weight amplification')
    p.add_argument('--opacity_scale', type=float, default=10.0)
    p.add_argument('--albedo_scale', type=float, default=MS_ALBEDO_DEFAULT)
    p.add_argument('--extent', type=float, default=5.0)
    p.add_argument('--ignore_asset_albedo', action='store_true')
    p.add_argument('--crf', type=int, default=18, help='x264 quality (lower=better)')
    p.add_argument('--no_video', action='store_true', help='Skip the MP4 compile')
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def _video_build_scene_dict(args, asset_dir) -> dict:
    from gfields.rendering.pipeline import (
        detect_asset_info, load_pyramid_level, create_integrator_config,
        create_environment_config)
    info = detect_asset_info(str(asset_dir), use_columns_representation=args.use_columns_representation,
                             use_factorized_columns_representation=args.use_factorized_columns_representation, use_fgc_bvh=args.use_fgc_bvh,
                             use_fgc_xz_bvh=args.use_fgc_xz_bvh, use_fgc_grid_sampling=args.use_fgc_grid_sampling)
    scene_dict: dict = {
        'type': 'scene',
        'integrator': create_integrator_config(
            multiple_scattering=True, max_depth=args.max_depth,
            use_nee=not args.no_nee,
            stochastic_sampling=args.stochastic_sampling,
            nee_transmittance=args.nee_transmittance,
            use_anyhit_sampling=(True if args.use_anyhit_sampling else None),
            use_anyhit=(False if args.no_anyhit else None),
            residual_weight_clamp=args.residual_weight_clamp),
        'environment': create_environment_config(
            multiple_scattering=True,
            envmap_path=args.envmap if os.path.exists(args.envmap) else None,
            envmap_scale=args.envmap_scale),
    }
    for level in range(info.num_levels):
        scene_dict[f'primitives_pyr{level}'] = load_pyramid_level(
            info, level, opacity_scale=args.opacity_scale,
            albedo_scale=args.albedo_scale, extent=args.extent,
            use_asset_albedo=not args.ignore_asset_albedo)
    return scene_dict


def _video_auto_distance(scene_dict, args):
    from gfields.cameras import compute_asset_aabb_from_scene_dict
    aabb = compute_asset_aabb_from_scene_dict(scene_dict)
    if aabb is None:
        return (args.distance or 24.0), [0.0, 0.0, 0.0]
    center = [float(c) for c in aabb['center']]
    if args.distance is not None:
        return float(args.distance), center
    diag = float(np.linalg.norm(aabb['size']))
    half_fov = np.deg2rad(0.5 * args.fov)
    dist = (0.5 * diag) / max(np.tan(half_fov), 1e-3) * args.distance_scale
    return dist, center


def _validate_fgc_grid_sampling(args, multiple_scattering):
    # require the gaussian any-hit sampler before building the experiment grid.
    if args.use_fgc_grid_sampling and (not multiple_scattering or not args.stochastic_sampling or not args.use_anyhit_sampling or args.no_anyhit):
        raise ValueError('FGC grid sampling requires multiple scattering and enabled stochastic any-hit sampling')


def run_video() -> None:
    from gfields.rendering.pipeline import (
        envmap_to_world_transform, get_asset_name, resolve_asset_path)
    from gfields.cameras import create_side_top_camera
    from gfields.rendering import video as video_io
    args = _video_parse_args()
    _validate_fgc_grid_sampling(args, multiple_scattering=True)
    asset_dir = resolve_asset_path(args.asset)
    # Prefer the human-readable asset name (e.g. "smoke") over the resolved
    # "optimized_asset_pyrN" subfolder when naming the outputs.
    name = get_asset_name(asset_dir)
    if name.startswith('optimized_asset_pyr') or name == 'npy_data':
        name = get_asset_name(Path(asset_dir).parent)
    # output/<asset>/video_<motion>_spp<N>/ , matching the still-render layout.
    out_dir = Path(args.output) / name / f'video_{args.motion}_spp{args.spp}'
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f'Rendering {args.motion} video: {asset_dir}')
    print(f'  envmap: {args.envmap}  | frames: {args.frames} @ {args.framerate}fps'
          f'  | {args.resolution}x{args.resolution} spp={args.spp}')

    scene_dict = _video_build_scene_dict(args, asset_dir)
    distance, center = _video_auto_distance(scene_dict, args)
    scene = mi.load_dict(scene_dict)
    res = args.resolution

    # For the envmap motion we drive the emitter transform through traverse.
    params = mi.traverse(scene)
    env_key = next((k for k in params.keys() if k.endswith('.to_world')
                    and ('env' in k.lower() or 'emitter' in k.lower())), None)
    fixed_sensor = create_side_top_camera(
        res, res, azimuth_deg=args.azimuth, elevation_deg=args.elevation,
        distance=distance, fov=args.fov, target=center)

    frame_paths: list = []
    for f in tqdm(range(args.frames), desc=f'{args.motion} frames'):
        u = f / max(args.frames, 1)
        if args.motion == 'turntable':
            sensor = create_side_top_camera(
                res, res, azimuth_deg=360.0 * u, elevation_deg=args.elevation,
                distance=distance, fov=args.fov, target=center)
            img = mi.render(scene, sensor=sensor, spp=args.spp, seed=args.seed)
        else:  # envmap motion
            if env_key is not None:
                params[env_key] = envmap_to_world_transform(360.0 * u, 0.0, 0.0, 0.0)
                params.update()
            img = mi.render(scene, params, sensor=fixed_sensor,
                            spp=args.spp, seed=args.seed)
        frame_path = str(out_dir / f'frame_{f:04d}.exr')
        mi.util.write_bitmap(frame_path, img)
        frame_paths.append(frame_path)

    if not args.no_video and frame_paths:
        out_mp4 = str(out_dir / 'render.mp4')
        video_io.assemble(frame_paths, out_mp4, framerate=args.framerate,
                          crf=args.crf)
    print(f'Done: {len(frame_paths)} frames in {out_dir}')


def main():
    # Support `render {asset|tomo|ms|video} ...`; `asset` is the default mode so
    # the bare `render <asset> ...` form keeps working. `tomo` / `ms` inject the
    # preset flags from gfields.presets (user flags follow and override them).
    if len(sys.argv) > 1 and sys.argv[1] in ('asset', 'tomo', 'ms', 'video'):
        _mode = sys.argv.pop(1)
        if _mode == 'video':
            return run_video()
        if _mode in ('tomo', 'ms'):
            from gfields.presets import RENDER_MODES
            sys.argv[1:1] = RENDER_MODES[_mode]  # before user args -> user wins
    args = parse_args()
    apply_asset_render_defaults(args)
    _validate_fgc_grid_sampling(args, args.multiple_scattering)
    if args.use_fgc_delta_tracking and not args.use_fgc_factor_mesh:
        raise ValueError('--use_fgc_delta_tracking requires --use_fgc_factor_mesh')
    if args.use_fgc_mixture_sampling and (not args.use_fgc_factor_mesh or args.use_fgc_delta_tracking):
        raise ValueError('--use_fgc_mixture_sampling requires --use_fgc_factor_mesh and replaces delta tracking')
    # keep mesh boxes independent of the optional planar coverage path.
    if args.use_fgc_factor_mesh:
        if args.use_fgc_bvh or args.use_fgc_xz_bvh or args.use_fgc_grid_sampling:
            raise ValueError('--use_fgc_factor_mesh replaces the FGC AABB and grid sampling modes')
    args.use_fgc_planar_coverage &= not args.no_fgc_planar_coverage

    # require the gaussian any-hit path and preserve contiguous children in level zero.
    if args.use_fgc_planar_coverage or args.use_fgc_factor_mesh:
        if not (args.use_factorized_columns_representation and args.kernel == 'gaussian'
                and args.multiple_scattering and args.stochastic_sampling
                and args.use_anyhit_sampling and not args.no_anyhit):
            raise ValueError('FGC mesh and planar coverage require FGC Gaussian multiple scattering with stochastic any-hit sampling')
        if (args.max_level > 0 or args.render_pyramid_gaussian or args.render_pyramid_laplacian or args.use_fgc_lut
                or args.primitive_subset is not None or args.prune_threshold is not None or args.refine):
            raise ValueError('FGC mesh and planar coverage require complete level-zero FGC geometry')
    if args.fgc_lut_file and not args.use_fgc_lut:
        raise ValueError('--fgc_lut_file requires --use_fgc_lut')
    if args.use_fgc_lut:
        # select the level-zero lut path and exclude incompatible geometry modes.
        if not args.use_factorized_columns_representation or args.use_columns_representation:
            raise ValueError('--use_fgc_lut requires --use_factorized_columns_representation')
        if args.kernel not in ('gaussian', 'gabor_gaussian_mixture'):
            raise ValueError('--use_fgc_lut requires a Gaussian kernel')
        if (args.use_fgc_xz_bvh or args.use_fgc_grid_sampling
                or args.render_pyramid_gaussian or args.render_pyramid_laplacian or args.max_level > 0
                or args.adaptive_extent or args.refine or args.prune_threshold is not None):
            raise ValueError('--use_fgc_lut requires level zero and full FGC groups')
        if (min(args.fgc_lut_xz_res, args.fgc_lut_y_res) < 2 or args.spp < 1
                or not np.isfinite(args.fgc_lut_step) or args.fgc_lut_step <= 0
                or not np.isfinite(args.asset_scale) or args.asset_scale <= 0
                or not np.isfinite(args.opacity_scaler) or args.opacity_scaler < 0):
            raise ValueError('FGC LUT needs texture resolutions >= 2, positive step, asset scale and spp, and nonnegative opacity')

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    if args.asset is None:
        raise ValueError("Asset path is required")

    # Accept an experiment folder (containing optimized_asset_pyr*) as well as an
    # already-resolved asset directory.
    from gfields.rendering.pipeline import resolve_asset_path
    args.asset = str(resolve_asset_path(args.asset))

    # Check if this is a steerable asset
    if is_steerable_asset(args.asset):
        if args.use_columns_representation or args.use_factorized_columns_representation or args.use_fgc_bvh or args.use_fgc_xz_bvh or args.use_fgc_grid_sampling:
            raise ValueError('Column representation cannot be used with a steerable asset')
        print("=" * 60)
        print("Steerable Asset Detected")
        print("=" * 60)
        render_steerable_asset(args)
        return
    
    # Detect pyramid asset structure
    asset_info = detect_asset_info(args.asset, use_columns_representation=args.use_columns_representation,
                                   use_factorized_columns_representation=args.use_factorized_columns_representation,
                                   use_fgc_bvh=args.use_fgc_bvh and not args.use_fgc_lut,
                                   use_fgc_xz_bvh=args.use_fgc_xz_bvh, use_fgc_grid_sampling=args.use_fgc_grid_sampling)
    if asset_info.fgc_tilt_levels and (args.use_fgc_planar_coverage or args.use_fgc_factor_mesh or args.use_fgc_lut):
        raise ValueError('Tilted FGC assets require per-Gaussian rendering')
    print(f"Detected asset: {asset_info}")

    # use the fitted archive's texture sizes when naming and rendering outputs.
    lut_tables = None
    if args.fgc_lut_file:
        with np.load(args.fgc_lut_file, allow_pickle=False) as archive:
            lut_tables = dict(archive)
        args.fgc_lut_xz_res = lut_tables['xz'].shape[1]
        args.fgc_lut_y_res = lut_tables['y'].shape[1]
    
    # One-shot pre-render refinement (opt-in, non-destructive): adaptively clamp
    # per-primitive extents and/or prune negligible primitives. --refine turns on
    # both; --adaptive_extent / --prune_threshold enable each half on its own.
    do_clamp = args.adaptive_extent or args.refine
    prune_threshold = args.prune_threshold
    if prune_threshold is None and args.refine:
        prune_threshold = ADAPTIVE_REFINE_DEFAULT
    do_prune = prune_threshold is not None

    if do_clamp or do_prune:
        if not ADAPTIVE_EXTENT_AVAILABLE:
            print("Warning: adaptive_extent module not available, using default extents")
        else:
            what = " + ".join([w for w, on in
                               (("adaptive extents", do_clamp), ("pruning", do_prune)) if on])
            print(f"\nRefining asset before render ({what})...")
            import gfields.io
            for level in range(asset_info.num_levels):
                # Load scales, omega, opacities for this level from the unified
                # per-level .ply store.
                # reuse column expansion for refinement instead of reading the vertex layout.
                if asset_info.use_columns_representation or asset_info.use_factorized_columns_representation:
                    a = load_pyramid_level(asset_info, level, extent=asset_info.extents[level], use_asset_albedo=True)
                else:
                    a = gfields.io.load_ellipsoid_ply(
                        os.path.join(asset_info.ply_folder, f'root.primitives_pyr{level}.ply'))
                scales = np.asarray(a['scales'], dtype=np.float32)

                omega = np.asarray(a['omega'], dtype=np.float32) if 'omega' in a else None
                opac_key = next((k for k in ('opacities', 'sigma_t', 'sigmat') if k in a), None)
                opacities = np.asarray(a[opac_key], dtype=np.float32) if opac_key else None

                keep_mask, per_prim_extents = refine_level_arrays(
                    scales, omega=omega, opacities=opacities,
                    prune_threshold=prune_threshold,
                    prune_include_frequency=args.prune_include_frequency,
                    clamp=do_clamp,
                    base_extent=args.kernel_extent, min_extent=args.min_extent,
                    extent_threshold=args.extent_threshold,
                    envelope_only=args.envelope_only,
                )

                summary = [f"n={len(scales)}"]
                if per_prim_extents is not None:
                    asset_info.extents[level] = per_prim_extents
                    summary.append(f"extent=[{per_prim_extents.min():.3f}, {per_prim_extents.max():.3f}] "
                                   f"mean={per_prim_extents.mean():.3f}")
                if keep_mask is not None:
                    asset_info.prune_masks[level] = keep_mask
                    kept = int(keep_mask.sum())
                    summary.append(f"kept {kept}/{len(keep_mask)} (pruned {len(keep_mask) - kept})")
                print(f"  Level {level}: " + ", ".join(summary))
            print()

    # Determine rendering mode
    if args.render_pyramid_gaussian:
        render_mode = 'gaussian_pyr'
    elif args.render_pyramid_laplacian:
        render_mode = 'laplacian_pyr'
    else:
        render_mode = 'full'
    
    scattering_mode = 'multi' if args.multiple_scattering else 'tomography'

    # Setup output configuration: output/<asset>/<flags summary>/
    output_config = OutputConfig(
        base_dir=args.output,
        asset_name=get_asset_name(args.asset),
        flags_summary=build_flags_summary(args, render_mode, scattering_mode),
    )

    # Create experiment output directory
    os.makedirs(output_config.experiment_dir, exist_ok=True)
    print(f"Output directory: {output_config.experiment_dir}")
    
    # Create cameras
    cameras = create_cameras(
        cam_count=args.cam_count,
        cam_res_x=args.cam_res_x,
        cam_res_y=args.cam_res_y,
        cam_scale=args.cam_scale,
        use_perspective=args.use_perspective_cam,
        fov=args.cam_fov,
        distance=args.cam_distance,
        elevation=args.cam_elevation,
        azimuth_span=args.cam_azimuth_span,
    )
    
    # Render based on mode
    if args.use_fgc_lut:
        render_fgc_lut(args, asset_info, cameras, output_config, tables=lut_tables)
    elif args.render_pyramid_gaussian or args.render_pyramid_laplacian:
        render_pyramid_mode(args, asset_info, cameras, output_config)
    else:
        render_full_asset(args, asset_info, cameras, output_config)
    
    print(f"Rendering complete. Output saved to: {output_config.experiment_dir}")


def render_fgc_lut(args, asset_info, cameras, output_config, tables=None):
    # bake the source factors only when the caller has no directly fitted textures.
    from gfields.rendering.fgc_lut import FgcLutVolume, load_fgc_luts

    if tables is None:
        ply_path = Path(asset_info.ply_folder) / 'root.primitives_pyr0.ply'
        cache_dir = Path(args.output) / '.fgc_lut_cache'
        tables = load_fgc_luts(ply_path, cache_dir, args.fgc_lut_xz_res, args.fgc_lut_y_res)
    volume = FgcLutVolume(tables, args.asset_scale, args.opacity_scaler,
                          use_tracking=args.fgc_lut_sampling == 'tracking', use_bvh=args.use_fgc_bvh)
    texture_bytes = tables['xz'].nbytes + tables['y'].nbytes
    print(f'Level 0: {volume.group_count} groups (FGC LUT, {texture_bytes / 2**20:.3f} MiB of FP16 texels)')
    if args.use_fgc_bvh:
        print(f'FGC LUT traversal: OptiX BVH with {volume.group_count} AABBs')

    # reuse the render settings for isotropic scattering and the environment emitter.
    settings = {}
    if args.multiple_scattering:
        rgb = args.albedo_rgb if args.albedo_rgb is not None else (tables['albedo'] if args.use_asset_albedo else [1.0] * 3)
        albedo = np.asarray(rgb) * args.albedo
        if not np.isfinite(albedo).all() or np.any((albedo < 0) | (albedo > 1)):
            raise ValueError('FGC LUT scattering albedo must be between zero and one')
        if min(args.max_depth, args.rr_depth) < -1:
            raise ValueError('FGC LUT scattering depths must be nonnegative or -1')
        environment = create_environment_config(
            multiple_scattering=True, envmap_path=args.envmap or None, envmap_scale=args.envmap_scale,
            envmap_rotation_x=args.envmap_rotation_x, envmap_rotation_y=args.envmap_rotation_y,
            envmap_rotation_z=args.envmap_rotation_z)
        settings = dict(environment=mi.load_dict(environment), albedo=mi.Color3f(*albedo.tolist()),
                        max_depth=args.max_depth, rr_depth=args.rr_depth)

    # cap working memory by limiting ray and group pairs per tile.
    batch_pixels = max(1, (1 << 19) // (volume.group_count * args.spp))
    render_frames(args, cameras, output_config,
                  lambda camera: volume.render(camera, args.spp, args.fgc_lut_step, batch_pixels, **settings))


def render_pyramid_mode(args, asset_info: AssetInfo, cameras: List, output_config: OutputConfig):
    """Render pyramid levels (Gaussian or Laplacian)."""
    
    # Determine effective number of levels
    max_level = asset_info.num_levels if args.max_level < 0 else min(args.max_level + 1, asset_info.num_levels)
    
    for level_idx in range(max_level):
        print(f"Rendering pyramid level {level_idx}...")
        
        # Build scene dict
        scene_dict = {
            'type': 'scene',
            'integrator': create_integrator_config(
                multiple_scattering=args.multiple_scattering,
                use_nee=not args.no_nee,
                kernel_type=args.kernel,
                max_depth=args.max_depth,
                pyramid_level_count=max_level,
                stochastic_selection_criteria=args.stochastic_selection_criteria,
                stochastic_selection_criteria_nee=args.stochastic_selection_criteria_nee,
                power_law_beta=args.power_law_beta,
                power_law_beta_nee=args.power_law_beta_nee,
                rr_depth=args.rr_depth,
                rr_nee_depth=args.rr_nee_depth,
                max_overlaps=args.max_overlaps,
                rr_depth_primitive=args.rr_depth_primitive,
                max_depth_primitive=args.max_depth_primitive,
                solver_type=args.solver_type,
                solver_max_iterations=args.solver_max_iterations,
                asset_encoding='simple',  # Pyramid assets always use simple encoding
                num_orientations=args.num_orientations,
                orientation_selection=args.orientation_selection,
                orientation_selection_nee=args.orientation_selection_nee,
                orientation_threshold=args.orientation_threshold,
                orientation_decay_rate=args.orientation_decay_rate,
                importance_mix_weight=args.importance_mix_weight,
                bin_rotation=args.bin_rotation,
                stochastic_sampling=args.stochastic_sampling,
                nee_transmittance=args.nee_transmittance,
                use_anyhit_sampling=(True if args.use_anyhit_sampling
                                     else None),
                use_anyhit=(False if args.no_anyhit else
                            (True if args.use_anyhit else None)),
                residual_weight_clamp=args.residual_weight_clamp,
                use_kernel_freeze=args.use_kernel_freeze,
                isotropic=False,  # asset renders use the HG phase (g=0.857)
            ),
            'environment': create_environment_config(
                multiple_scattering=args.multiple_scattering,
                envmap_path=args.envmap,
                envmap_scale=args.envmap_scale,
                envmap_rotation_x=args.envmap_rotation_x,
                envmap_rotation_y=args.envmap_rotation_y,
                envmap_rotation_z=args.envmap_rotation_z,
            ),
        }

        # For Gaussian pyramid: accumulate levels 0..level_idx
        # For Laplacian pyramid: only render level_idx
        if args.render_pyramid_laplacian:
            levels_to_render = [level_idx]
        else:
            levels_to_render = range(level_idx + 1)
        
        for j in levels_to_render:
            # Use per-level extent from asset, or fall back to command-line argument
            level_extent = asset_info.extents.get(j, args.kernel_extent)
            primitives = load_pyramid_level(
                asset_info, j, albedo_scale=args.albedo, opacity_scale=args.opacity_scaler,
                primitive_subset=_level_primitive_subset(asset_info, j, args),
                extent=level_extent, world_scale=args.asset_scale,
                albedo_rgb=args.albedo_rgb, use_asset_albedo=args.use_asset_albedo,
            )
            primitives['visibility_mask'] = 2 ** j
            scene_dict[f'primitives_pyr{j}'] = primitives

        # Render and save
        if args.render_all_cams:
            scene = mi.load_dict(scene_dict)
            for cam_idx, cam in enumerate(cameras):
                img = render_single_frame(scene, cam, args.spp)
                output_path = output_config.get_frame_path(level_idx=level_idx, cam_idx=cam_idx)
                mi.util.write_bitmap(output_path, img)
                print(f"  Saved: {os.path.basename(output_path)}")
        else:
            scene = mi.load_dict(scene_dict)
            img = render_single_frame(scene, cameras[args.cam_index], args.spp)
            output_path = output_config.get_frame_path(level_idx=level_idx)
            mi.util.write_bitmap(output_path, img)
            print(f"  Saved: {os.path.basename(output_path)}")

        # Cleanup
        gc.collect()
        dr.flush_kernel_cache()


def render_full_asset(args, asset_info: AssetInfo, cameras: List, output_config: OutputConfig):
    """Render full asset with all pyramid levels."""
    
    # Determine effective number of levels
    max_level = asset_info.num_levels if args.max_level < 0 else min(args.max_level + 1, asset_info.num_levels)
    use_fgc_coverage_mesh = args.use_fgc_planar_coverage or args.use_fgc_factor_mesh
    if use_fgc_coverage_mesh and max_level != 1:
        raise ValueError('Use --max_level 0 for FGC mesh and planar coverage')
    
    # Build scene dict with all levels
    scene_dict = {
        'type': 'scene',
        'integrator': create_integrator_config(
            multiple_scattering=args.multiple_scattering,
            use_nee=not args.no_nee,
            kernel_type=args.kernel,
            max_depth=args.max_depth,
            pyramid_level_count=max_level,
            stochastic_selection_criteria=args.stochastic_selection_criteria,
            stochastic_selection_criteria_nee=args.stochastic_selection_criteria_nee,
            power_law_beta=args.power_law_beta,
            power_law_beta_nee=args.power_law_beta_nee,
            rr_depth=args.rr_depth,
            rr_nee_depth=args.rr_nee_depth,
            max_overlaps=args.max_overlaps,
            rr_depth_primitive=args.rr_depth_primitive,
            max_depth_primitive=args.max_depth_primitive,
            solver_type=args.solver_type,
            solver_max_iterations=args.solver_max_iterations,
            asset_encoding='simple',
            num_orientations=args.num_orientations,
            orientation_selection=args.orientation_selection,
            orientation_selection_nee=args.orientation_selection_nee,
            orientation_threshold=args.orientation_threshold,
            orientation_decay_rate=args.orientation_decay_rate,
            importance_mix_weight=args.importance_mix_weight,
            bin_rotation=args.bin_rotation,
            stochastic_sampling=args.stochastic_sampling,
            nee_transmittance=args.nee_transmittance,
            use_anyhit_sampling=(True if args.use_anyhit_sampling else None),
            use_anyhit=(False if args.no_anyhit else
                        (True if args.use_anyhit else None)),
            residual_weight_clamp=args.residual_weight_clamp,
            use_kernel_freeze=args.use_kernel_freeze,
        ),
        'environment': create_environment_config(
            multiple_scattering=args.multiple_scattering,
            envmap_path=args.envmap,
            envmap_scale=args.envmap_scale,
            envmap_rotation_x=args.envmap_rotation_x,
            envmap_rotation_y=args.envmap_rotation_y,
            envmap_rotation_z=args.envmap_rotation_z,
        ),
    }
    
    # Add pyramid levels up to max_level
    for level in range(max_level):
        # Use per-level extent from asset, or fall back to command-line argument
        level_extent = asset_info.extents.get(level, args.kernel_extent)
        primitives = load_pyramid_level(
            asset_info, level, albedo_scale=args.albedo, opacity_scale=args.opacity_scaler,
            primitive_subset=_level_primitive_subset(asset_info, level, args),
            extent=level_extent, world_scale=args.asset_scale,
            albedo_rgb=args.albedo_rgb, use_asset_albedo=args.use_asset_albedo,
        )
        # visibility_mask = 2**level: the LODSelector's per-ray mask (driven by
        # pyramid_level_count + the selection criterion) picks which levels a ray
        # traverses. Requires the integrator to receive pyramid_level_count (see
        # create_integrator_config); without it the ray mask collapses to bit 0
        # and every Gabor level is hidden.
        vis_bit = 2 ** level
        primitives['visibility_mask'] = vis_bit
        scene_dict[f'primitives_pyr{level}'] = primitives
        # Get actual primitive count from the loaded centers tensor
        actual_count = primitives['centers'].shape[0]
        if isinstance(level_extent, np.ndarray):
            extent_str = f"per-prim (mean={level_extent.mean():.2f}, range=[{level_extent.min():.2f}, {level_extent.max():.2f}])"
        else:
            extent_str = f"{level_extent:.3f}"
        print(f"Level {level}: {actual_count} primitives (visibility_mask={vis_bit}, extent={extent_str})")

    if use_fgc_coverage_mesh:
        from gfields.rendering.fgc_coverage import fgc_coverage_geometry

        # add a coverage-only mesh that keeps the original child ids.
        _, xz_count, y_count = asset_info.factorized_group_shapes[0]
        entry = scene_dict['primitives_pyr0']
        footprint_count = entry['centers'].shape[0] // y_count
        if args.use_fgc_planar_coverage:
            geometry = fgc_coverage_geometry(entry, y_count)
            print(f'FGC coverage: {footprint_count} XZ footprints ({xz_count}/group), {2 * footprint_count} triangles')
        else:
            geometry = dict(entry, visibility_mask=0x80)
            print(f'FGC coverage: {entry["centers"].shape[0]} per-Gaussian UV shells')

        # keep factor boxes on the free-flight and shadow paths.
        if args.use_fgc_factor_mesh:
            entry.update(shell='box', fgc_y_count=y_count)
            if args.use_fgc_delta_tracking:
                entry['fgc_delta_tracking'] = True
            if args.use_fgc_mixture_sampling:
                entry['fgc_mixture_sampling'] = True
            print(f'FGC free flight and shadows: {footprint_count} XZ mesh boxes ({12 * footprint_count} triangles)')
        primitives = mi.load_dict(entry)
        scene_dict.update(primitives_pyr0=primitives, fgc_coverage=geometry)

    # use the same frame timing and output as the lut renderer.
    scene = mi.load_dict(scene_dict)
    if use_fgc_coverage_mesh:
        integrator = scene.integrator()
        integrator.fgc_coverage_render_shape = mi.ShapePtr(primitives)
        if not args.use_fgc_planar_coverage:
            integrator.fgc_gaussian_coverage_mask = geometry['visibility_mask']

    # bound scratch memory for any-hit coverage without lowering spp or overlap capacity.
    if args.multiple_scattering and args.stochastic_sampling and args.use_anyhit_sampling and not args.no_anyhit:
        from gfields.rendering.coverage_tiles import render_coverage_tiles

        render_frame = lambda camera: render_coverage_tiles(scene, camera, args.spp, args.max_overlaps)
    else:
        render_frame = lambda camera: mi.render(scene, sensor=camera, spp=args.spp, seed=0)
    render_frames(args, cameras, output_config, render_frame)

    gc.collect()
    dr.flush_kernel_cache()


def render_steerable_asset(args):
    """Render a steerable pyramid asset."""
    
    # Load steerable asset
    steerable_info = load_steerable_asset(
        args.asset,
        opacity_scale=args.opacity_scaler,
        albedo_scale=args.albedo if args.multiple_scattering else 0.0,
        default_extent=args.kernel_extent,
        world_scale=args.asset_scale,
        albedo_rgb=args.albedo_rgb,
    )
    
    # Determine rendering mode
    scattering_mode = 'multi' if args.multiple_scattering else 'tomography'

    # Setup output configuration: output/<asset>/<flags summary>/
    output_config = OutputConfig(
        base_dir=args.output,
        asset_name=get_asset_name(args.asset),
        flags_summary=build_flags_summary(args, 'steerable', scattering_mode),
    )
    os.makedirs(output_config.experiment_dir, exist_ok=True)
    print(f"Output directory: {output_config.experiment_dir}")
    
    # Create cameras
    cameras = create_cameras(
        cam_count=args.cam_count,
        cam_res_x=args.cam_res_x,
        cam_res_y=args.cam_res_y,
        cam_scale=args.cam_scale,
        use_perspective=args.use_perspective_cam,
        fov=args.cam_fov,
        distance=args.cam_distance,
        elevation=args.cam_elevation,
        azimuth_span=args.cam_azimuth_span,
    )
    
    # Build scene dict
    if args.multiple_scattering:
        integrator_dict = {
            'type': ('gfields_prb_stochastic' if args.stochastic_sampling
                     else 'gfields_prb'),
            'max_depth': args.max_depth,
            'kernel_normalized': True,
            'kernel_type': 'gabor_gaussian_mixture',
            'pyramid_level_count': steerable_info.num_frequency_levels,
            'asset_encoding': 'steerable',
            'num_orientations': steerable_info.num_orientations,
            'stochastic_selection_criteria': args.stochastic_selection_criteria,
            'stochastic_selection_criteria_nee': args.stochastic_selection_criteria_nee,
            'power_law_beta': args.power_law_beta,
            'power_law_beta_nee': args.power_law_beta_nee,
            'orientation_selection': args.orientation_selection,
            'orientation_selection_nee': args.orientation_selection_nee,
            'orientation_threshold': args.orientation_threshold,
            'orientation_decay_rate': args.orientation_decay_rate,
            'importance_mix_weight': args.importance_mix_weight,
            'solver_type': args.solver_type,
            'solver_max_iterations': args.solver_max_iterations,
            'max_overlaps': args.max_overlaps,
            'rr_depth_primitive': args.rr_depth_primitive,
            'max_depth_primitive': args.max_depth_primitive,
            'use_nee': not args.no_nee,
        }
        if args.stochastic_sampling:
            integrator_dict['nee_transmittance'] = args.nee_transmittance
            if args.use_anyhit_sampling:
                integrator_dict['use_anyhit_sampling'] = True
            if args.no_anyhit:
                integrator_dict['use_anyhit'] = False
            elif args.use_anyhit:
                integrator_dict['use_anyhit'] = True
            if args.residual_weight_clamp is not None:
                integrator_dict['residual_weight_clamp'] = args.residual_weight_clamp
        if args.rr_depth > -1:
            integrator_dict['rr_depth'] = args.rr_depth
        if args.rr_nee_depth > -1:
            integrator_dict['rr_nee_depth'] = args.rr_nee_depth
        if args.bin_rotation is not None:
            integrator_dict['bin_rotation'] = mi.ScalarQuaternion4f(*args.bin_rotation)
        
        # Environment
        if args.envmap and os.path.exists(args.envmap):
            environment = {
                'type': 'envmap',
                'filename': args.envmap,
                'scale': args.envmap_scale,
                'to_world': envmap_to_world_transform(
                    0.0,
                    args.envmap_rotation_x,
                    args.envmap_rotation_y,
                    args.envmap_rotation_z,
                ),
            }
        else:
            environment = {'type': 'constant'}
    else:
        integrator_dict = {
            'type': 'gfields_tomography',
            'asset_encoding': 'steerable',
            'max_depth': args.max_depth,
            'kernel_normalized': True,
            'kernel_full_range': True,
            'kernel_type': 'gabor_gaussian_mixture',
            'render_marginalization': True,
            'pyramid_level_count': steerable_info.num_frequency_levels,
            'num_orientations': steerable_info.num_orientations,
            'stochastic_selection_criteria': args.stochastic_selection_criteria,
            'power_law_beta': args.power_law_beta,
            'orientation_selection': args.orientation_selection,
            'orientation_threshold': args.orientation_threshold,
            'orientation_decay_rate': args.orientation_decay_rate,
            'importance_mix_weight': args.importance_mix_weight,
        }
        if args.bin_rotation is not None:
            integrator_dict['bin_rotation'] = mi.ScalarQuaternion4f(*args.bin_rotation)
        if args.use_anyhit:
            integrator_dict['use_anyhit'] = True
        if args.use_kernel_freeze:
            integrator_dict['use_kernel_freeze'] = True

        environment = {'type': 'constant'}
    
    scene_dict = {
        'type': 'scene',
        'integrator': integrator_dict,
        'environment': environment,
    }
    
    # Add all primitives
    for subband_key, prim_dict in steerable_info.primitives_dict.items():
        scene_dict[f'primitives_{subband_key}'] = prim_dict

    # Load and render
    print(f"\nLoading scene...")
    scene = mi.load_dict(scene_dict)

    # Render based on mode
    if args.render_all_cams:
        for cam_idx, cam in enumerate(cameras):
            print(f"Rendering camera {cam_idx}...")
            img = render_single_frame(scene, cam, args.spp)
            output_path = output_config.get_frame_path(cam_idx=cam_idx)
            mi.util.write_bitmap(output_path, img)
            print(f"  Saved: {os.path.basename(output_path)}")
    else:
        print(f"Rendering camera {args.cam_index}...")
        img = render_single_frame(scene, cameras[args.cam_index], args.spp)
        output_path = output_config.get_frame_path()
        mi.util.write_bitmap(output_path, img)
        print(f"Saved: {os.path.basename(output_path)}")
    
    print(f"\nRendering complete. Output saved to: {output_config.experiment_dir}")
    
    gc.collect()
    dr.flush_kernel_cache()


def render_frames(args, cameras: List, output_config: OutputConfig, render_frame):
    # select single-run timing or the standard repeated benchmark.
    benchmark = args.benchmark_run_count > 0
    if benchmark:
        render_frame = vp.benchmark.wrap_function('Render', nb_runs=args.benchmark_run_count,
                                                   nb_dry_runs=args.benchmark_dry_runs, log_level=2)(render_frame)

    # time and save each selected camera using the standard output names.
    indices = range(len(cameras)) if args.render_all_cams else (args.cam_index,)
    for index in indices:
        if benchmark:
            label = f'cam_{index}' if args.render_all_cams else 'single_cam'
            image = render_frame(cameras[index], label=label)
        else:
            with vp.benchmark.single_run('Rendering'):
                image = render_frame(cameras[index])
        path = output_config.get_frame_path(cam_idx=index if args.render_all_cams else None,
                                            suffix='benchmark' if benchmark else '')
        mi.util.write_bitmap(path, image)
        print(f'Saved: {os.path.basename(path)}')


if __name__ == '__main__':
    main()
