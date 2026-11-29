"""Compare hardware XZ point coverage with individual analytic ellipsoids."""

import tempfile
import unittest

import drjit as dr
import mitsuba as mi
import numpy as np

from gfields.rendering.fgc_coverage import fgc_coverage_geometry
from gfields.rendering.pipeline import detect_asset_info, load_pyramid_level
from gfields.tests.test_factorized_column_ply import save_factors


def collect(scene, points, mask=1):
    # allocate one pair buffer per query and wait for the native writes.
    capacity = 64
    lanes = dr.width(points)
    buffer = dr.zeros(mi.UInt32, 2 * capacity * lanes)
    addresses = mi.UInt64(mi.device_address(buffer)) + mi.UInt64(dr.arange(mi.UInt32, lanes)) * (8 * capacity)
    ray = mi.Ray3f(points, mi.Vector3f(0, 1, 0))
    ray.maxt = 16
    ray.mask = mask
    count = scene.ray_collect_ellipsoids(ray, addresses, capacity).numpy()
    children = buffer.numpy().reshape(lanes, capacity, 2)[:, :, 1]
    return [tuple(sorted(row[:n])) for row, n in zip(children, count)]


@unittest.skipUnless(mi.variant().startswith('cuda'), 'planar coverage requires CUDA')
class FgcPlanarCoverageTests(unittest.TestCase):
    def test_rotated_overlapping_factors(self):
        with tempfile.TemporaryDirectory() as directory:
            _, _, asset, _ = save_factors(directory)
            info = detect_asset_info(asset, use_factorized_columns_representation=True)
            geometry = load_pyramid_level(info, 0, extent=info.extents[0])
            proxies = fgc_coverage_geometry(geometry, info.factorized_group_shapes[0][2])
            reference = dict(geometry, type='ellipsoids')
            reference.pop('shell')
            analytic = mi.load_dict({'type': 'scene', 'volume': reference})
            planar = mi.load_dict({'type': 'scene', 'coverage': proxies, 'volume': reference})

        # include factor centers, identical xz at different heights, and vacuum.
        centers = np.asarray(geometry['centers'])
        random = np.random.default_rng(42).uniform(-1, 1, (10000, 3))
        probes = np.array([[0.2, y, 0.1] for y in (-5, -0.2, 0, 0.2, 5)])
        points = mi.Point3f(np.ascontiguousarray(np.vstack((centers, probes, random)).T))
        expected = collect(analytic, points)
        actual = collect(planar, points)
        coverage = next(shape for shape in planar.shapes() if shape.id() == 'coverage')
        self.assertEqual(coverage.primitive_count(), 8)
        self.assertTrue(all(i in expected[i] for i in range(len(centers))))
        self.assertGreater(max(map(len, expected)), 1)
        self.assertEqual(actual, expected)
        self.assertEqual(collect(planar, mi.Point3f(centers[0]), mask=2), [()])

        # an ordinary trace sees the same geometry even when its mask includes all bits.
        origin = mi.Point3f(float(centers[0, 0]), 3, float(centers[0, 2]))
        ray = mi.Ray3f(origin, mi.Vector3f(0, -1, 0))
        ray.mask = 255
        np.testing.assert_array_equal(planar.ray_intersect_preliminary(ray).t.numpy(),
                                      analytic.ray_intersect_preliminary(ray).t.numpy())
