"""Check compact FGC texture baking and transmittance integration."""

import tempfile
import unittest

import drjit as dr
import mitsuba as mi
import numpy as np

import gfields
from gfields.io import load_ellipsoid_ply
from gfields.rendering.fgc_lut import FgcLutVolume, load_fgc_luts
from gfields.tests.test_factorized_column_ply import save_factors


@unittest.skipUnless(mi.variant().startswith('cuda'), 'FGC LUT rendering requires CUDA textures')
class FgcLutTests(unittest.TestCase):
    def test_per_xz_height_weights_bake_distinct_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, path = save_factors(directory, per_xz_y_weights=True)
            factors = load_ellipsoid_ply(path, use_factorized_columns_representation=True)
            tables = load_fgc_luts(path, directory, 128, 128)
        self.assertEqual(tables['xz'].shape, (4, 128, 128))
        self.assertFalse(np.allclose(tables['y'][0], tables['y'][1]))

        # evaluate each texture pair at its xz center and first axial center.
        x, z = factors['column_center_xz'].T
        y = np.repeat(factors['primitive_center_y'].reshape(2, 3)[:, 0], 2)
        scale_y = np.repeat(factors['primitive_scale_y'].reshape(2, 3), 2, axis=0)
        center_y = np.repeat(factors['primitive_center_y'].reshape(2, 3), 2, axis=0)
        q = ((y[:, None] - center_y) / scale_y) ** 2
        axial = np.sum(np.where(q <= factors['extent']**2, factors['y_weight'].reshape(4, 3) *
                               np.exp(-0.5 * q) / (np.sqrt(2 * np.pi) * scale_y), 0), axis=1)
        xz = factors['xz_weight'] / (2 * np.pi * factors['column_scale_xz'].prod(axis=1))
        expected = np.repeat(factors['group_opacity'], 2) * xz * axial
        volume = FgcLutVolume(tables)
        actual = volume._density(mi.Point3f(x, y, z), volume.lower, volume.upper,
                                 dr.arange(mi.UInt32, 4), volume.weights, True)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=0.01)

    def test_cached_textures_match_factor_values(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, path = save_factors(directory)
            factors = load_ellipsoid_ply(path, use_factorized_columns_representation=True)
            tables = load_fgc_luts(path, directory, 128, 128)
            cached = load_fgc_luts(path, directory, 128, 128)
        for name in tables:
            np.testing.assert_array_equal(tables[name], cached[name])
        self.assertEqual(tables['xz'].dtype, np.float16)
        self.assertEqual(tables['y'].dtype, np.float16)

        # compare paired texture lookups against a direct, separately truncated gaussian sum.
        volume = FgcLutVolume(tables)
        groups = dr.arange(mi.UInt32, 2)
        points = np.array([[0.23, 0.185, 0.14], [0.38, 0.285, -0.06]])
        actual = volume._density(mi.Point3f(np.ascontiguousarray(points.T)), volume.lower, volume.upper, groups, volume.weights, True)
        expected = []
        for group, (x, y, z) in enumerate(points):
            xz_rows, y_rows = slice(2 * group, 2 * group + 2), slice(3 * group, 3 * group + 3)
            dx, dz = (np.array([x, z]) - factors['column_center_xz'][xz_rows]).T
            sx, sz = factors['column_scale_xz'][xz_rows].T
            theta = factors['column_quaternions'][xz_rows]
            c, s = np.cos(theta), np.sin(theta)
            q = ((c * dx - s * dz) / sx) ** 2 + ((s * dx + c * dz) / sz) ** 2
            xz = np.sum(np.where(q <= factors['extent']**2, factors['xz_weight'][xz_rows] * np.exp(-0.5 * q) / (2 * np.pi * sx * sz), 0))
            sy = factors['primitive_scale_y'][y_rows]
            q = ((y - factors['primitive_center_y'][y_rows]) / sy) ** 2
            axial = np.sum(np.where(q <= factors['extent']**2, factors['y_weight'][y_rows] * np.exp(-0.5 * q) / (np.sqrt(2 * np.pi) * sy), 0))
            expected.append(factors['group_opacity'][group] * xz * axial)
        np.testing.assert_allclose(actual.numpy(), expected, rtol=0.004)

    def test_transmittance_adds_overlapping_segments(self):
        # check an overlapping ray, a parallel miss, and a ray starting inside both groups.
        tables = dict(xz=np.ones((2, 4, 4), np.float16), y=np.ones((2, 4), np.float16),
                      lower=np.array([[0, 0, 0], [0, 0.25, 0]], np.float32),
                      upper=np.array([[1, 1, 1], [1, 0.75, 1]], np.float32), weights=np.array([1, 2], np.float32))
        volume = FgcLutVolume(tables, world_scale=2, opacity_scale=4)
        rays = mi.Ray3f(mi.Point3f([1, 4, 1], [-1, -1, 1], 1), mi.Vector3f(0, 1, 0))
        transmission = dr.exp(-volume.optical_depth(rays, 0.08))
        np.testing.assert_allclose(transmission.numpy(), np.exp([-2, 0, -1]), rtol=1e-6)

    def test_free_flight_samples_summed_extinction(self):
        # overlapping homogeneous groups have an analytic piecewise exponential cdf.
        tables = dict(xz=np.ones((2, 4, 4), np.float16), y=np.ones((2, 4), np.float16),
                      lower=np.array([[0, 0, 0], [0, 0.25, 0]], np.float32),
                      upper=np.array([[1, 1, 1], [1, 0.75, 1]], np.float32), weights=np.array([1, 2], np.float32))
        volume = FgcLutVolume(tables)
        count = 16_384
        rays = mi.Ray3f(mi.Point3f(0.5, dr.full(mi.Float, -1, count), 0.5), mi.Vector3f(0, 1, 0))
        seed = mi.PCG32(count, initseq=dr.arange(mi.UInt64, count)).next_uint32()
        distance = volume.sample_free_flight(rays, 0.17, seed).numpy()
        self.assertTrue(np.all(distance >= 1.0))
        for t, depth in [(1.125, 0.125), (1.5, 1.0), (2.0, 2.0)]:
            self.assertAlmostEqual(np.mean(distance >= t), np.exp(-depth), delta=0.012)

    def test_bvh_preserves_lut_candidates_and_sampling(self):
        # cover ordinary hits, saturated slots, interior starts and a clipped miss.
        boxes = np.zeros((10, 3), np.float32)
        boxes[:9, 0] = np.arange(9) * 0.01
        boxes[9, 0] = 2
        tables = dict(xz=np.ones((10, 4, 4), np.float16), y=np.ones((10, 4), np.float16),
                      lower=boxes, upper=boxes + 1, weights=np.linspace(0.2, 1, 10, dtype=np.float32))
        rays = mi.Ray3f(mi.Point3f([0.5, 2.5, 2.5, 2.5, 0.5, 2.95], [-1, 0.5, -1, -1, 0.5, -1],
                                  [0.5, 0.5, 0.5, 0.5, 0.5, 0.95]), mi.Vector3f(0, 1, 0))
        rays.maxt = mi.Float([3, 0.2, 0.5, 2, 2, 3])
        active = mi.Bool([True, True, True, False, True, True])
        brute, bvh = FgcLutVolume(tables), FgcLutVolume(tables, use_bvh=True)

        # compare exact intervals before comparing sampled results.
        candidates = []
        for volume in (brute, bvh):
            lanes, _, _, _, _, groups, _, near, far = volume._candidate_segments(rays, active)
            candidates.append(sorted(zip(lanes.numpy(), groups.numpy(), near.numpy(), far.numpy())))
        self.assertEqual([sum(row[0] == lane for row in candidates[1]) for lane in range(6)], [9, 1, 0, 0, 9, 1])
        np.testing.assert_array_equal(candidates[0], candidates[1])
        for tracking in (False, True):
            brute.use_tracking = bvh.use_tracking = tracking
            seed = mi.UInt32([3, 7, 8, 1, 42, 5])
            np.testing.assert_allclose(brute.sample_free_flight(rays, 0.025, seed, active).numpy(),
                                       bvh.sample_free_flight(rays, 0.025, seed, active).numpy(), rtol=1e-6)
            np.testing.assert_allclose(brute.transmittance(rays, 0.025, seed).numpy(),
                                       bvh.transmittance(rays, 0.025, seed).numpy(), rtol=1e-6)

        # cover wavefronts with only saturated rays or with no candidate at all.
        for x in (0.5, 5):
            ray = mi.Ray3f(mi.Point3f(x, -1, 0.5), mi.Vector3f(0, 1, 0))
            seed = mi.UInt32(3)
            np.testing.assert_allclose(brute.sample_free_flight(ray, 0.025, seed).numpy(),
                                       bvh.sample_free_flight(ray, 0.025, seed).numpy(), rtol=1e-6)

    def test_tracking_matches_integrated_nonuniform_texture(self):
        # overlap two nonuniform columns and clip the ray before both columns end.
        tables = dict(xz=np.ones((2, 4, 4), np.float16),
                      y=np.array([[0.0, 0.25, 1.0, 0.5], [0.75, 1.0, 0.125, 0.0]], np.float16),
                      lower=np.array([[0, 0, 0], [0, 0.25, 0]], np.float32),
                      upper=np.array([[1, 1, 1], [1, 1.25, 1]], np.float32), weights=np.array([1, 2], np.float32))
        volume = FgcLutVolume(tables)
        probe = mi.Ray3f(mi.Point3f(0.5, 0.125, 0.5), mi.Vector3f(0, 1, 0))
        probe.maxt = 0.625
        expected = float(dr.exp(-volume.optical_depth(probe, 0.0005))[0])

        # compare the no-collision frequency and mean ratio-tracking estimator.
        count = 65_536
        rays = mi.Ray3f(dr.repeat(probe.o, count), probe.d)
        rays.maxt = probe.maxt
        rng = mi.PCG32(count, initseq=dr.arange(mi.UInt64, count))
        distance = volume.sample_free_flight(rays, 1.0, rng.next_uint32()).numpy()
        transmission = volume.transmittance(rays, 1.0, rng.next_uint32()).numpy()
        self.assertTrue(np.all(distance[np.isfinite(distance)] < float(probe.maxt[0])))
        self.assertTrue(np.all((transmission >= 0) & (transmission <= 1)))
        self.assertAlmostEqual(float(np.isinf(distance).mean()), expected, delta=0.009)
        self.assertAlmostEqual(float(transmission.mean()), expected, delta=0.009)

        # a ray outside every column has no collision and unit transmittance.
        miss = mi.Ray3f(mi.Point3f(2, 0, 2), probe.d)
        self.assertTrue(np.isinf(float(volume.sample_free_flight(miss, 1.0, mi.UInt32(7))[0])))
        self.assertEqual(float(volume.transmittance(miss, 1.0, mi.UInt32(7))[0]), 1.0)

    def test_multiple_bounces_restore_energy_in_conservative_medium(self):
        # compare direct transmission and scattering under constant colored illumination.
        tables = dict(xz=np.ones((1, 4, 4), np.float16), y=np.ones((1, 4), np.float16),
                      lower=np.zeros((1, 3), np.float32), upper=np.ones((1, 3), np.float32), weights=np.ones(1, np.float32))
        volume = FgcLutVolume(tables)
        count = 8192
        rays = mi.Ray3f(mi.Point3f(0.5, dr.full(mi.Float, -1, count), 0.5), mi.Vector3f(0, 1, 0))
        color = np.array([0.25, 0.5, 0.75])
        environment = mi.load_dict({'type': 'constant', 'radiance': {'type': 'rgb', 'value': color.tolist()}})
        results = []
        for max_depth in (0, 1, 12):
            rng = mi.PCG32(count, initseq=dr.arange(mi.UInt64, count))
            image = volume._scatter(rays, rng, 0.17, environment, mi.Color3f(1), max_depth, -1)
            results.append(image.numpy().mean(axis=1))
        np.testing.assert_allclose(results[0], color * np.exp(-1), atol=0.012)
        self.assertTrue(np.all(results[1] > results[0]))
        self.assertTrue(np.all(results[2] > results[1]))
        np.testing.assert_allclose(results[2], color, atol=0.006)

    def test_direct_fit_updates_both_factors_and_exports_renderable_density(self):
        from gfields.training.fit_fgc_lut import FgcLutFit

        # fit independent target densities inside two overlapping boxes from constant texels.
        lower, upper = np.zeros((2, 3)), np.ones((2, 3))
        model = FgcLutFit(lower, upper, 8, 8, 1.0, 0.04)
        points = mi.Point3f([0.2, 0.8, 2.0], [0.3, 0.7, 0.5], [0.4, 0.6, 0.5])
        target = mi.Float([0.25, 3.0, 0.0])
        for _ in range(60):
            dr.backward(dr.mean(dr.square(model.eval_density(points) - target)))
            model.opt.step()
        prediction = model.eval_density(points).numpy()
        np.testing.assert_allclose(prediction, target.numpy(), atol=0.10)
        for name in ('xz', 'y'):
            self.assertTrue(np.all(model.opt[name].numpy() >= 0))
            self.assertTrue(np.any(model.opt[name].numpy() != 1))

        # check conversion to the hardware texture path, including the packed group amplitudes.
        volume = FgcLutVolume(model.export(np.zeros(3, dtype=np.float32)))
        density = volume._density(mi.Point3f(0.2, 0.3, 0.4), volume.lower, volume.upper,
                                  dr.arange(mi.UInt32, 2), volume.weights, True)
        np.testing.assert_allclose(float(dr.sum(density)[0]), prediction[0], atol=0.005)
