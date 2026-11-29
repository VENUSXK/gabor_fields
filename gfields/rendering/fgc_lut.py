"""Bake FGC factors into local textures for GPU transmittance and scattering."""

import hashlib
import tempfile
from pathlib import Path

import drjit as dr
import mitsuba as mi
import numpy as np

from gfields.io import load_ellipsoid_ply


def fgc_factor_support(factors):
    """Return per-group bounds and per-factor splat bounds in asset coordinates."""
    if 'group_tilt_x' in factors:
        raise ValueError('FGC LUT bounds require upright groups')
    if factors.get('per_xz_y_weights', False):
        raise ValueError('FGC LUT requires shared height weights within each group')

    # project the rotated xz ellipses onto the axes and bound the y intervals.
    groups = factors['group_count']
    extent = factors['extent']
    xz_centers = factors['column_center_xz'].reshape(groups, -1, 2).astype(np.float64)
    xz_scales = factors['column_scale_xz'].reshape(groups, -1, 2).astype(np.float64)
    angles = factors['column_quaternions'].reshape(groups, -1)
    y_centers = factors['primitive_center_y'].reshape(groups, -1).astype(np.float64)
    y_scales = factors['primitive_scale_y'].reshape(groups, -1).astype(np.float64)
    cosine, sine = np.cos(angles), np.sin(angles)
    sx, sz = xz_scales[..., 0], xz_scales[..., 1]
    xz_radius = extent * np.stack((np.hypot(cosine * sx, sine * sz), np.hypot(sine * sx, cosine * sz)), axis=-1)
    xz_min, xz_max = xz_centers - xz_radius, xz_centers + xz_radius
    y_min, y_max = y_centers - extent * y_scales, y_centers + extent * y_scales

    # enclose every factor of a group in a single world-space box.
    lower = np.column_stack((xz_min[..., 0].min(1), y_min.min(1), xz_min[..., 1].min(1)))
    upper = np.column_stack((xz_max[..., 0].max(1), y_max.max(1), xz_max[..., 1].max(1)))
    return lower, upper, xz_min, xz_max, y_min, y_max


def bake_fgc_luts(factors, xz_resolution, y_resolution):
    # keep each xz factor's own height mixture when the asset uses per-xz weights.
    if factors.get('per_xz_y_weights', False):
        groups, j, k = (factors[name] for name in ('group_count', 'xz_gaussians_per_group', 'y_gaussians_per_group'))
        weights = np.repeat(factors['group_opacity'], j) * factors['xz_weight'].reshape(-1)
        factors = dict(factors, group_count=groups * j, xz_gaussians_per_group=1, per_xz_y_weights=False,
                       group_opacity=weights, xz_weight=np.ones_like(weights))
        for name in ('primitive_center_y', 'primitive_scale_y'):
            factors[name] = np.repeat(factors[name].reshape(groups, 1, k), j, axis=1).reshape(-1)

    # collect factor geometry and its reusable support bounds.
    groups, j, k = (factors[name] for name in ('group_count', 'xz_gaussians_per_group', 'y_gaussians_per_group'))
    extent = factors['extent']
    lower, upper, xz_min, xz_max, y_min, y_max = fgc_factor_support(factors)
    xz_centers = factors['column_center_xz'].reshape(groups, j, 2).astype(np.float64)
    sx, sz = factors['column_scale_xz'].reshape(groups, j, 2).astype(np.float64).transpose(2, 0, 1)
    angles = factors['column_quaternions'].reshape(groups, j)
    cosine, sine = np.cos(angles), np.sin(angles)
    y_centers = factors['primitive_center_y'].reshape(groups, k).astype(np.float64)
    y_scales = factors['primitive_scale_y'].reshape(groups, k).astype(np.float64)

    # splat each normalized 2d gaussian into its bounding rectangle in the xz texture.
    xz_lut = np.zeros((groups, xz_resolution, xz_resolution), dtype=np.float32)
    y_lut = np.zeros((groups, y_resolution), dtype=np.float32)
    xz_weights = factors['xz_weight'].reshape(groups, j)
    y_weights = factors['y_weight'].reshape(groups, k)
    xz_positions = (np.arange(xz_resolution) + 0.5) / xz_resolution
    y_positions = (np.arange(y_resolution) + 0.5) / y_resolution
    for group in range(groups):
        x, _, z = lower[group, :, None] + (upper - lower)[group, :, None] * xz_positions
        for index in range(j):
            x0, z0 = xz_min[group, index]
            x1, z1 = xz_max[group, index]
            xs = slice(x.searchsorted(x0), x.searchsorted(x1, side='right'))
            zs = slice(z.searchsorted(z0), z.searchsorted(z1, side='right'))
            dx = x[xs][None, :] - xz_centers[group, index, 0]
            dz = z[zs][:, None] - xz_centers[group, index, 1]
            c, s = cosine[group, index], sine[group, index]
            q = ((c * dx - s * dz) / sx[group, index]) ** 2 + ((s * dx + c * dz) / sz[group, index]) ** 2
            weight = xz_weights[group, index] / (2 * np.pi * sx[group, index] * sz[group, index])
            xz_lut[group, zs, xs] += np.where(q <= extent**2, weight * np.exp(-0.5 * q), 0.0)

        # splat each normalized 1d gaussian into its interval in the y texture.
        y = lower[group, 1] + (upper - lower)[group, 1] * y_positions
        for index in range(k):
            ys = slice(y.searchsorted(y_min[group, index]), y.searchsorted(y_max[group, index], side='right'))
            scale = y_scales[group, index]
            distance = (y[ys] - y_centers[group, index]) / scale
            y_lut[group, ys] += y_weights[group, index] * np.exp(-0.5 * distance**2) / (np.sqrt(2 * np.pi) * scale)

    return pack_fgc_luts(xz_lut, y_lut, lower, upper, factors['group_opacity'], factors['albedo'])


def pack_fgc_luts(xz_lut, y_lut, lower, upper, group_opacity, albedo):
    # normalize texture values before fp16 conversion and preserve their amplitudes.
    xz_peak, y_peak = xz_lut.max(axis=(1, 2)), y_lut.max(axis=1)
    xz_lut = xz_lut / np.where(xz_peak > 0, xz_peak, 1)[:, None, None]
    y_lut = y_lut / np.where(y_peak > 0, y_peak, 1)[:, None]
    weights = (group_opacity.astype(np.float64) * xz_peak * y_peak).astype(np.float32)
    return dict(xz=xz_lut.astype(np.float16), y=y_lut.astype(np.float16),
                lower=lower.astype(np.float32), upper=upper.astype(np.float32), weights=weights, albedo=albedo)


def sample_fgc_lut_factors(xz_texture, y_texture, uvw, layer, active=True):
    # sample at the center of the group layer while interpolating the spatial axes.
    xz = xz_texture.eval(mi.Point3f(uvw[0], uvw[2], layer), active)[0]
    y = y_texture.eval(mi.Point2f(uvw[1], layer), active)[0]
    return mi.Float(xz) * mi.Float(y)


def load_fgc_luts(ply_path, cache_dir, xz_resolution, y_resolution):
    # key the cache on the source asset and texture dimensions.
    digest = hashlib.sha256(Path(ply_path).read_bytes()).hexdigest()[:20]
    cache_path = Path(cache_dir) / f'fgc_lut_v2_{digest}_{xz_resolution}_{y_resolution}.npz'
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as cached:
            return dict(cached)

    # publish the baked tables atomically for reuse by other render runs.
    factors = load_ellipsoid_ply(ply_path, use_factorized_columns_representation=True)
    tables = bake_fgc_luts(factors, xz_resolution, y_resolution)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache_path.parent, suffix='.npz', delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        np.savez(temporary_path, **tables)
        temporary_path.replace(cache_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return tables


class FgcLutVolume:
    def __init__(self, tables, world_scale=1.0, opacity_scale=1.0, *, use_tracking=True, use_bvh=False):
        # store xz and y textures in separate group layers at their texel centers.
        self.group_count = len(tables['weights'])
        self.xz = mi.Texture3f16(dr.cuda.ad.TensorXf16(tables['xz'][..., None]))
        self.y = mi.Texture2f16(dr.cuda.ad.TensorXf16(tables['y'][..., None]))

        # follow the existing asset scaling of centers and normalized gaussian mass.
        self.lower = mi.Point3f(np.ascontiguousarray(tables['lower'].T * world_scale))
        self.upper = mi.Point3f(np.ascontiguousarray(tables['upper'].T * world_scale))
        weights = tables['weights'] * (opacity_scale / world_scale**3)
        self.weights = mi.Float(weights)
        self.bvh = None
        if use_bvh:
            # upload one exact texture domain per optix custom primitive.
            lower, upper = (np.asarray(tables[key] * world_scale, np.float32) for key in ('lower', 'upper'))
            bounds = np.concatenate((lower, upper), axis=1)
            entry = dict(type='ellipsoids', fgc_lut_bounds=mi.TensorXf(bounds),
                         centers=mi.TensorXf((lower + upper) * 0.5), scales=mi.TensorXf((upper - lower) * 0.5),
                         quaternions=mi.TensorXf(np.tile(np.array([0, 0, 0, 1], np.float32), (self.group_count, 1))),
                         extent=1.0)
            self.bvh = mi.load_dict(dict(type='scene', columns=entry))
        self.use_tracking = use_tracking
        if use_tracking:
            # interpolated nonnegative texels stay below the product of their peaks.
            xz, y = tables['xz'], tables['y']
            if any(np.any(data < 0) or not np.isfinite(data).all() for data in (xz, y, weights)):
                raise ValueError('FGC LUT tracking requires finite nonnegative densities')
            peak = xz.max(axis=(1, 2)).astype(np.float32) * y.max(axis=1).astype(np.float32)
            majorants = np.asarray(weights * peak * 1.00001, dtype=np.float32)
            if not np.isfinite(majorants).all():
                raise ValueError('FGC LUT tracking requires finite majorants')
            self.majorants = mi.Float(majorants)

    def _density(self, point, lower, upper, group, weight, active):
        # look up both factors in the selected group and restore their density amplitude.
        uvw = (point - lower) / (upper - lower)
        layer = (mi.Float(group) + 0.5) / self.group_count
        return weight * sample_fgc_lut_factors(self.xz, self.y, uvw, layer, active)

    def optical_depth(self, ray, step_size):
        return self._march_groups(ray, step_size, mi.Bool(True))

    def sample_free_flight(self, ray, step_size, seed, active=True):
        # the nearest event from independent groups samples their summed extinction.
        if self.use_tracking:
            return self._track_groups(ray, mi.Bool(active), mi.UInt32(seed), sample_distance=True)
        return self._march_groups(ray, step_size, mi.Bool(active), mi.UInt32(seed))

    def transmittance(self, ray, step_size, seed):
        if self.use_tracking:
            return self._track_groups(ray, mi.Bool(True), mi.UInt32(seed), sample_distance=False)
        return dr.exp(-self.optical_depth(ray, step_size))

    def _bvh_pairs(self, ray, active):
        # collect a small number of ids per ray and rescan only saturated slots.
        ray_count = dr.width(ray.o)
        capacity = min(8, self.group_count)
        buffer = dr.empty(mi.UInt32, 2 * capacity * ray_count)
        slots = dr.arange(mi.UInt32, ray_count)
        addresses = mi.UInt64(mi.device_address(buffer)) + mi.UInt64(slots) * (8 * capacity)
        counts = self.bvh.ray_collect_ellipsoids(ray, addresses, capacity, active)
        dr.eval(counts)
        saturated = (counts == capacity) if capacity < self.group_count else dr.full(mi.Bool, False, ray_count)

        # compact valid ids before touching the texture bounds.
        pairs = dr.arange(mi.UInt32, ray_count * capacity)
        ray_index = pairs // capacity
        valid = (pairs % capacity < dr.gather(mi.UInt32, counts, ray_index)) & ~dr.gather(mi.Bool, saturated, ray_index)
        slots = dr.compress(valid)
        overflow = dr.compress(saturated)
        group, ray_index = slots, slots
        if dr.width(slots):
            group = dr.gather(mi.UInt32, buffer, 2 * slots + 1)
            ray_index = slots // capacity
        if not dr.width(overflow):
            return group, ray_index

        # rebuild all pairs for saturated rays so no candidate is lost.
        pairs = dr.arange(mi.UInt32, dr.width(overflow) * self.group_count)
        overflow_rays = dr.gather(mi.UInt32, overflow, pairs // self.group_count)
        overflow_groups = pairs % self.group_count
        if not dr.width(slots):
            return overflow_groups, overflow_rays
        return dr.concat([group, overflow_groups]), dr.concat([ray_index, overflow_rays])

    def _candidate_segments(self, ray, active):
        # compute the same clipped intervals for both candidate sources.
        if self.bvh is None:
            pairs = dr.arange(mi.UInt32, dr.width(ray.o) * self.group_count)
            group, ray_index = pairs % self.group_count, pairs // self.group_count
        else:
            group, ray_index = self._bvh_pairs(ray, active)
        if not dr.width(ray_index):
            # an entire wavefront can miss after scattering.
            point, direction, scalar = mi.Point3f(), mi.Vector3f(), mi.Float()
            return ray_index, point, direction, point, point, group, scalar, scalar, scalar
        origin = dr.gather(mi.Point3f, ray.o, ray_index)
        direction = dr.gather(mi.Vector3f, ray.d, ray_index)
        lower = dr.gather(mi.Point3f, self.lower, group)
        upper = dr.gather(mi.Point3f, self.upper, group)
        weight = dr.gather(mi.Float, self.weights, group)
        parallel = direction == 0
        safe_direction = dr.select(parallel, 1.0, direction)
        t0, t1 = (lower - origin) / safe_direction, (upper - origin) / safe_direction
        near = dr.maximum(0.0, dr.max(dr.select(parallel, -dr.inf, dr.minimum(t0, t1))))
        far = dr.minimum(dr.gather(mi.Float, ray.maxt, ray_index), dr.min(dr.select(parallel, dr.inf, dr.maximum(t0, t1))))
        hit = dr.gather(mi.Bool, active, ray_index) & (near < far) & (weight > 0)
        hit &= ~dr.any(parallel & ((origin < lower) | (origin > upper)))

        # compact misses and keep each pair's original ray and group ids.
        indices = dr.compress(hit)
        return tuple(dr.gather(type(value), value, indices)
                     for value in (ray_index, origin, direction, lower, upper, group, weight, near, far))

    @staticmethod
    def _first_event(ray_count, ray_index, distance):
        # unsigned float bits preserve the order of nonnegative distances for cuda atomic min.
        first = dr.full(mi.UInt32, 0x7f800000, ray_count)
        dr.scatter_reduce(dr.ReduceOp.Min, first, dr.reinterpret_array(mi.UInt32, distance), ray_index)
        return dr.reinterpret_array(mi.Float, first)

    def _track_groups(self, ray, active, seed, *, sample_distance):
        ray_count = dr.width(ray.o)
        ray_index, origin, direction, lower, upper, group, weight, near, far = self._candidate_segments(ray, active)
        if dr.width(ray_index) == 0:
            return dr.full(mi.Float, dr.inf if sample_distance else 1.0, ray_count)

        # use independent proposals for each ray and group, measured along the ray parameter.
        majorant = dr.gather(mi.Float, self.majorants, group)
        rate = majorant * dr.norm(direction)
        # use a zero lane offset so the same ray and group keep their stream after reordering.
        rng = mi.PCG32(1, initstate=mi.UInt64(dr.gather(mi.UInt32, seed, ray_index)), initseq=mi.UInt64(group))

        def keep_tracking(t, result, _rng):
            pending = (result == dr.inf) if sample_distance else dr.isfinite(result)
            return pending & (t < far) & (rate > 0)

        def track(t, result, rng):
            active = keep_tracking(t, result, rng)
            step = -dr.log(dr.maximum(rng.next_float32(active), 1e-38)) / dr.select(active, rate, 1.0)

            # move at least one ulp when the sampled step rounds to zero.
            next_t = dr.reinterpret_array(mi.Float, dr.reinterpret_array(mi.UInt32, dr.abs(t)) + 1)
            t = dr.maximum(t + step, next_t)
            inside = active & (t < far)
            density = self._density(origin + direction * t, lower, upper, group, weight, inside)
            fraction = dr.clip(density / dr.select(inside, majorant, 1.0), 0.0, 1.0)
            if sample_distance:
                accept = inside & (rng.next_float32(inside) < fraction)
                result = dr.select(accept, t, result)
            else:
                result += dr.log(1.0 - dr.select(inside, fraction, 0.0))
            return t, result, rng

        _, result, _ = dr.while_loop((near, dr.full(mi.Float, dr.inf if sample_distance else 0.0, dr.width(group)), rng),
                                     keep_tracking, track, label='fgc LUT delta tracking' if sample_distance else 'fgc LUT ratio tracking')
        if sample_distance:
            return self._first_event(ray_count, ray_index, result)

        # sum log-transmittances because cuda has atomic add but no float atomic multiply.
        log_transmittance = dr.zeros(mi.Float, ray_count)
        dr.scatter_reduce(dr.ReduceOp.Add, log_transmittance, result, ray_index)
        return dr.exp(log_transmittance)

    def _march_groups(self, ray, step_size, active, seed=None):
        # retain midpoint integration as the deterministic reference and legacy sampling mode.
        sample_distance = seed is not None
        ray_count = dr.width(ray.o)
        ray_index, origin, direction, lower, upper, group, weight, near, far = self._candidate_segments(ray, active)
        if dr.width(ray_index) == 0:
            return dr.full(mi.Float, dr.inf if sample_distance else 0.0, ray_count)
        count = mi.UInt32(dr.ceil((far - near) / step_size))
        spacing = (far - near) / count

        # sample an exponential optical depth independently for every candidate group.
        if sample_distance:
            ray_seed = dr.gather(mi.UInt32, seed, ray_index)
            rng = mi.PCG32(1, initstate=mi.UInt64(ray_seed), initseq=mi.UInt64(group))
            threshold = -dr.log(dr.maximum(1.0 - rng.next_float32(), 1e-38))
            threshold = dr.maximum(threshold, 1e-8)

        def march(index, integrated, distance):
            active = index < count
            start = near + mi.Float(index) * spacing
            point = origin + direction * (start + 0.5 * spacing)
            density = self._density(point, lower, upper, group, weight, active)
            mass = dr.select(active, density * spacing, 0.0)
            if sample_distance:
                # invert the constant density in the step that crosses the threshold.
                crosses = (mass > 0) & (integrated + mass >= threshold)
                fraction = (threshold - integrated) / dr.select(crosses, mass, 1.0)
                distance = dr.select(crosses, start + fraction * spacing, distance)
            return index + 1, integrated + mass, distance

        _, integrated, distance = dr.while_loop(
            (mi.UInt32(0), mi.Float(0), mi.Float(dr.inf)),
            lambda index, _, distance: (index < count) & (distance == dr.inf), march, label='fgc LUT optical depth')

        # reduce the independent group results back to one value per ray.
        if sample_distance:
            return self._first_event(ray_count, ray_index, distance)
        depth = dr.zeros(mi.Float, ray_count)
        dr.scatter_reduce(dr.ReduceOp.Add, depth, integrated, ray_index)
        return depth

    def _scatter(self, ray, rng, step_size, environment, albedo, max_depth, rr_depth):
        # start every path with unit throughput and accumulate escaping environment light.
        active = dr.full(mi.Bool, True, dr.width(ray.o))
        throughput, radiance = mi.Color3f(1.0), mi.Color3f(0.0)
        depth = 0
        while dr.any(active):
            distance = self.sample_free_flight(ray, step_size, rng.next_uint32(), active)
            escaped = active & ~dr.isfinite(distance)
            si = mi.SurfaceInteraction3f()
            si.wi = -ray.d
            radiance += dr.select(escaped, throughput * environment.eval(si, escaped), 0.0)
            if depth == max_depth:
                break

            # scatter isotropically and use throughput roulette for later bounces.
            active &= ~escaped
            throughput *= albedo
            active &= dr.max(throughput) > 0
            depth += 1
            if 0 <= rr_depth <= depth:
                survival = dr.minimum(dr.max(throughput), 0.95)
                active &= rng.next_float32() < survival
                throughput /= dr.select(active, survival, 1.0)

            # advance continuing paths to their sampled scattering locations.
            origin = ray.o + ray.d * dr.select(active, distance, 0.0)
            direction = mi.warp.square_to_uniform_sphere(mi.Point2f(rng.next_float32(), rng.next_float32()))
            ray = mi.Ray3f(origin, direction)
        return radiance

    def render(self, sensor, spp, step_size, batch_pixels, *, environment=None, albedo=None, max_depth=10, rr_depth=10):
        # reuse the mitsuba camera and sample each pixel with independent subpixel offsets.
        width, height = map(int, sensor.film().crop_size())
        channels = 3 if environment is not None else 1
        image = dr.zeros(mi.Float, width * height * channels)
        for start in range(0, width * height, batch_pixels):
            size = min(batch_pixels, width * height - start)
            samples = dr.arange(mi.UInt32, size * spp)
            pixels = samples // spp + start
            rng = mi.PCG32(size * spp, initseq=mi.UInt64(samples) + start * spp)
            offset = mi.Point2f(0.5) if spp == 1 else mi.Point2f(rng.next_float32(), rng.next_float32())
            uv = (mi.Point2f(pixels % width, pixels // width) + offset) / mi.Vector2f(width, height)
            ray, _ = sensor.sample_ray(0.0, 0.5, uv, mi.Point2f(0.5))

            # average pixel samples and keep working memory bounded per tile.
            if environment is None:
                values = self.transmittance(ray, step_size, rng.next_uint32())
            else:
                values = dr.ravel(self._scatter(ray, rng, step_size, environment, albedo, max_depth, rr_depth))
            averaged = dr.mean(mi.TensorXf(values, shape=(size, spp, channels)), axis=1)
            dr.scatter(image, averaged.array, dr.arange(mi.UInt32, size * channels) + start * channels)
            dr.eval(image)

        # export transmittance as rgb like the standard mitsuba renderer.
        if channels == 1:
            image = dr.repeat(image, 3)
        return mi.TensorXf(image, shape=(height, width, 3))
