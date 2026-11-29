"""Validate the factor-shell first-scatter query against analytic supports."""

import tempfile
import unittest

import drjit as dr
import mitsuba as mi
import numpy as np

import gfields
from gfields.rendering.fgc_factor_mesh import create_first_scatter_scene, sample_first_scatter
from gfields.tests.test_factorized_column_ply import save_factors


@unittest.skipUnless(mi.variant().startswith('cuda'), 'factor mesh requires CUDA')
class FgcFactorMeshTests(unittest.TestCase):
    def test_group_samplers_match_distance_and_child_distributions(self):
        for per_xz_y_weights in (False, True):
            with self.subTest(per_xz_y_weights=per_xz_y_weights):
                self._check_group_samplers_match_distance_and_child_distributions(per_xz_y_weights)

    def _check_group_samplers_match_distance_and_child_distributions(self, per_xz_y_weights):
        with tempfile.TemporaryDirectory() as directory:
            _, _, asset, _ = save_factors(directory, per_xz_y_weights=per_xz_y_weights)
            exact = create_first_scatter_scene(asset, 'factor_mesh', 0.12)
            delta = create_first_scatter_scene(asset, 'factor_mesh_delta', 0.12)
            mixture = create_first_scatter_scene(asset, 'factor_mesh_mixture', 0.12)

        # sample overlapping supports on oblique, horizontal and inside-start rays.
        samples = 65536
        origin = mi.Point3f([0.2, -0.02, 0.17], [-0.45, 0.09, -0.05], [0.1, 0.1, 0.1])
        direction = dr.normalize(mi.Vector3f([0.08, 1, 0.15], [1, 0, 1], [0, 0, 0]))
        ray = mi.Ray3f(dr.repeat(origin, samples), dr.repeat(direction, samples))
        ray.maxt = dr.repeat(mi.Float([0.53, 0.55, 0.3]), samples)
        ray.mask = 1
        seeds = mi.PCG32(3 * samples, initseq=dr.arange(mi.UInt64, 3 * samples)).next_uint32()
        exact_t, exact_id = sample_first_scatter(*exact, ray, seeds)
        exact_t, exact_id = exact_t.numpy().reshape(3, -1), exact_id.numpy().reshape(3, -1)
        for name, scene in (('delta', delta), ('mixture', mixture)):
            with self.subTest(sampler=name):
                actual_t, actual_id = sample_first_scatter(*scene, ray, seeds)
                actual_t, actual_id = actual_t.numpy().reshape(3, -1), actual_id.numpy().reshape(3, -1)
                # check the changed draws still match cdfs and child probabilities.
                self.assertTrue(np.any(np.isfinite(actual_t) != np.isfinite(exact_t)))
                for t in np.linspace(0, 0.55, 23):
                    np.testing.assert_allclose(np.mean(actual_t < t, axis=1), np.mean(exact_t < t, axis=1), atol=0.012)
                for child in range(12):
                    ref = (exact_id == child) & np.isfinite(exact_t)
                    actual = (actual_id == child) & np.isfinite(actual_t)
                    np.testing.assert_allclose(actual.mean(axis=1), ref.mean(axis=1), atol=0.012)

    def test_shadow_queries_keep_the_original_segment(self):
        for per_xz_y_weights in (False, True):
            with self.subTest(per_xz_y_weights=per_xz_y_weights):
                self._check_shadow_queries_keep_the_original_segment(per_xz_y_weights)

    def _check_shadow_queries_keep_the_original_segment(self, per_xz_y_weights):
        with tempfile.TemporaryDirectory() as directory:
            _, _, asset, _ = save_factors(directory, per_xz_y_weights=per_xz_y_weights)
            analytic, _ = create_first_scatter_scene(asset, 'gaussian_aabb', 4.0)
            shells, _ = create_first_scatter_scene(asset, 'factor_mesh', 4.0)

        # include vertical exits, mixed directions and segments ending inside a box.
        rng = np.random.default_rng(91)
        origin = mi.Point3f(np.ascontiguousarray(rng.uniform(-0.75, 0.75, (3, 4096)), dtype=np.float32))
        direction = mi.Vector3f(np.ascontiguousarray(rng.normal(size=(3, 4096)), dtype=np.float32))
        ray = mi.Ray3f(origin, dr.normalize(direction))
        ray.maxt = mi.Float(rng.uniform(0.005, 1.5, 4096).astype(np.float32))
        ray.mask = 1
        seeds = mi.PCG32(4096, initseq=dr.arange(mi.UInt64, 4096)).next_uint32()

        # compare both the optical depth and the seeded absorption decision.
        for flags in (mi.RayFlags.TransmittanceEllipsoids, mi.RayFlags.StochasticEllipsoids):
            expected = analytic.ray_transmittance_ellipsoids(ray, seeds, int(flags)).numpy()
            actual = shells.ray_transmittance_ellipsoids(ray, seeds, int(flags)).numpy()
            self.assertGreater(float(expected.max() - expected.min()), 0)
            np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-6)

    def test_intersect_overlapping_factors_and_short_interior_rays(self):
        for per_xz_y_weights in (False, True):
            with self.subTest(per_xz_y_weights=per_xz_y_weights):
                self._check_intersect_overlapping_factors_and_short_interior_rays(per_xz_y_weights)

    def _check_intersect_overlapping_factors_and_short_interior_rays(self, per_xz_y_weights):
        with tempfile.TemporaryDirectory() as directory:
            _, _, asset, _ = save_factors(directory, per_xz_y_weights=per_xz_y_weights)
            analytic = create_first_scatter_scene(asset, 'gaussian_aabb', 4.0)
            individual = create_first_scatter_scene(asset, 'gaussian_box', 4.0)
            shells = create_first_scatter_scene(asset, 'factor_mesh', 4.0)
            instanced = create_first_scatter_scene(asset, 'factor_mesh_ias', 4.0)
            self.assertEqual(individual[0].shapes()[0].primitive_count(), 3 * shells[0].shapes()[0].primitive_count())
            self.assertEqual(len(instanced[0].shapes()), 2)

        # sample downwards, from the side, wholly inside a shell, and outside the asset.
        origin = mi.Point3f([0.2, -0.3, 0.2, 0.2, 2], [-0.8, 0.02, 0.18, 0.18, -0.8], [0.1, -1, 0.1, 0.1, 0.1])
        direction = mi.Vector3f([0, 0, 0, 0.6, 0], [1, 0, 1, 0.8, 1], [0, 1, 0, 0, 0])
        batch_size = 512
        ray = mi.Ray3f(dr.repeat(origin, batch_size), dr.repeat(direction, batch_size))
        ray.maxt = dr.repeat(mi.Float([2, 2, 0.015, 0.02, 2]), batch_size)
        ray.mask = 1
        seeds = mi.PCG32(5 * batch_size, initseq=dr.arange(mi.UInt64, 5 * batch_size)).next_uint32()

        # require the same physical winner while ignoring hit ids in vacuum.
        ref_t, ref_id = sample_first_scatter(*analytic, ray, seeds)
        ref = ref_t.numpy()
        hit = np.isfinite(ref)
        self.assertGreater(int(np.count_nonzero(hit[2 * batch_size:4 * batch_size])), 0)
        self.assertFalse(hit[-batch_size:].any())
        for scene in (individual, shells, instanced):
            t, hit_id = sample_first_scatter(*scene, ray, seeds)
            actual = t.numpy()
            np.testing.assert_array_equal(np.isfinite(actual), hit)
            np.testing.assert_array_equal(hit_id.numpy()[hit], ref_id.numpy()[hit])
            np.testing.assert_allclose(actual[hit], ref[hit], rtol=3e-5, atol=2e-6)
