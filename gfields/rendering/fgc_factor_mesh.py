"""Compare first-scatter queries using FGC factor meshes and per-Gaussian geometry."""

import argparse
import time

import drjit as dr
import mitsuba as mi
import numpy as np

from gfields.cameras import create_cameras
from gfields.rendering.pipeline import detect_asset_info, load_pyramid_level, resolve_asset_path


def create_first_scatter_scene(asset, geometry, opacity_scale=1.0):
    # load original expanded gaussian parameters to keep primitive ids and sampling identical.
    info = detect_asset_info(resolve_asset_path(asset), use_factorized_columns_representation=True)
    entry = load_pyramid_level(info, 0, extent=info.extents[0], opacity_scale=opacity_scale)
    if geometry == 'factor_mesh_ias':
        return create_factor_mesh_instances(entry, info.factorized_group_shapes[0])
    if geometry in ('gaussian_box', 'factor_mesh', 'factor_mesh_delta', 'factor_mesh_mixture'):
        count = 1 if geometry == 'gaussian_box' else info.factorized_group_shapes[0][2]
        entry.update(shell='box', fgc_y_count=count)
        if geometry == 'factor_mesh_delta':
            entry['fgc_delta_tracking'] = True
        if geometry == 'factor_mesh_mixture':
            entry['fgc_mixture_sampling'] = True
    elif geometry == 'gaussian_aabb':
        entry['type'] = 'ellipsoids'
        entry.pop('shell')
    return mi.load_dict({'type': 'scene', 'volume': entry}), None


def create_factor_mesh_instances(entry, shape):
    # give every column one instance containing its xz factor shells.
    group_count, j, k = shape
    scene = {'type': 'scene'}
    shape_ids, offsets = [], []
    arrays = ('centers', 'scales', 'quaternions', 'opacities', 'omega', 'albedo')
    for group in range(group_count):
        start, end = group * j * k, (group + 1) * j * k
        factors = dict(entry, shell='box', fgc_y_count=k, fgc_primitive_offset=start)
        for name in arrays:
            factors[name] = entry[name][start:end]
        proxy = mi.load_dict(factors)
        group_shape = mi.load_dict({'type': 'shapegroup', 'factor_shells': proxy})
        scene[f'factor_group_{group}'] = group_shape
        scene[f'column_{group}'] = {'type': 'instance', 'shapegroup': group_shape}
        shape_ids.append(int(dr.reinterpret_array(mi.UInt32, mi.ShapePtr(proxy))[0]))
        offsets.append(start)

    # translate shape-local winners back to the expanded gaussian numbering.
    offset_by_shape = dr.zeros(mi.UInt32, max(shape_ids) + 1)
    dr.scatter(offset_by_shape, mi.UInt32(offsets), mi.UInt32(shape_ids))
    return mi.load_dict(scene), offset_by_shape


def sample_first_scatter(scene, offsets, ray, seed):
    distance, shape, primitive, _ = scene.ray_sample_ellipsoids(ray, seed, mi.Float(0))
    if offsets is not None:
        primitive += dr.gather(mi.UInt32, offsets, shape, dr.isfinite(distance))
    return distance, primitive


def benchmark(scene, offsets, ray, seed, warmup, runs):
    # time completed queries while keeping the compiled kernels warm.
    times = []
    for iteration in range(warmup + runs):
        start = time.perf_counter()
        distance, primitive = sample_first_scatter(scene, offsets, ray, seed)
        dr.eval(distance, primitive)
        dr.sync_thread()
        if iteration >= warmup:
            times.append((time.perf_counter() - start) * 1000.0)
    return distance.numpy(), primitive.numpy(), float(np.median(times))


def main():
    # expose the isolated query before integrating surface hits and subsequent bounces.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('asset')
    parser.add_argument('--width', type=int, default=320)
    parser.add_argument('--height', type=int, default=180)
    parser.add_argument('--elevation', type=float, default=75)
    parser.add_argument('--opacity_scale', type=float, default=1.0)
    parser.add_argument('--warmup', type=int, default=2)
    parser.add_argument('--runs', type=int, default=5)
    parser.add_argument('--compare_delta_tracking', action='store_true', help='Also time XZ-proposal delta tracking')
    parser.add_argument('--compare_mixture_sampling', action='store_true', help='Also time summed optical depth sampling')
    args = parser.parse_args()
    if min(args.width, args.height, args.runs) < 1 or args.warmup < 0:
        parser.error('Require positive image dimensions and run count, and nonnegative warm-up')

    # generate shared camera rays and identity-stable stochastic seeds.
    camera = create_cameras(1, args.width, args.height, use_perspective=True, fov=65, distance=3,
                            elevation=args.elevation)[0]
    pixel = dr.arange(mi.UInt32, args.width * args.height)
    uv = (mi.Point2f(pixel % args.width, pixel // args.width) + 0.5) / mi.Vector2f(args.width, args.height)
    ray, _ = camera.sample_ray(0, 0.5, uv, mi.Point2f(0.5))
    ray.mask = 1
    seed = mi.PCG32(dr.width(pixel), initseq=mi.UInt64(pixel)).next_uint32()
    dr.eval(ray, seed)
    dr.sync_thread()

    # compare end-to-end query time and finite flight winners with both baselines.
    results = {}
    modes = ('gaussian_aabb', 'gaussian_mesh', 'gaussian_box', 'factor_mesh', 'factor_mesh_ias')
    if args.compare_delta_tracking:
        modes += ('factor_mesh_delta',)
    if args.compare_mixture_sampling:
        modes += ('factor_mesh_mixture',)
    for mode in modes:
        scene, offsets = create_first_scatter_scene(args.asset, mode, args.opacity_scale)
        distance, primitive, elapsed = benchmark(scene, offsets, ray, seed, args.warmup, args.runs)
        results[mode] = distance, primitive
        print(f'{mode}: {elapsed:.3f} ms (median sync), {np.isfinite(distance).sum()} scattering events')
    failed = False
    for actual, reference in (('factor_mesh', 'gaussian_aabb'), ('factor_mesh', 'gaussian_mesh'),
                              ('factor_mesh', 'gaussian_box'), ('factor_mesh_ias', 'factor_mesh')):
        actual_t, actual_ids = results[actual]
        ref_t, ref_ids = results[reference]
        both_hit = np.isfinite(ref_t) & np.isfinite(actual_t)
        missed = np.count_nonzero(np.isfinite(ref_t) != np.isfinite(actual_t))
        wrong_id = np.count_nonzero(both_hit & (ref_ids != actual_ids))
        error = np.max(np.abs(actual_t[both_hit] - ref_t[both_hit]), initial=0)
        print(f'{actual} vs {reference}: {missed} hit/miss disagreements, {wrong_id} id disagreements, max distance error {error:.3g}')
        if reference != 'gaussian_mesh':
            failed |= bool(missed or wrong_id or not np.allclose(actual_t[both_hit], ref_t[both_hit], rtol=3e-5, atol=2e-6))
    if failed:
        raise SystemExit('First-scatter validation failed')


if __name__ == '__main__':
    main()
