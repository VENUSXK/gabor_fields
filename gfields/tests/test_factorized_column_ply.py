"""Check compact FGC assets, legacy formats, and per-Gaussian rendering."""
from math import erf
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mitsuba as mi
import plyfile
import gfields
from gfields.integrators.common import FactorizedGaussianColumn
from gfields.tests.test_factorized_gaussian_column import make_parameters
from gfields.training.regression import create_scene_dict_from_primitives, save_model
from gfields.io import load_ellipsoid_ply, ellipsoid_dict_to_ply
from gfields.rendering.pipeline import detect_asset_info, load_pyramid_level


def save_factors(directory, zero_weights=False, tilt=False, per_xz_y_weights=False):
    # use nonuniform factors with nonzero rotations and compact world-space geometry.
    parameters = make_parameters()
    parameters['column_center_xz'] = mi.Point2f([-0.3, 0.2, -0.1, 0.4], [-0.2, 0.1, 0.3, -0.1])
    parameters['column_quaternions'] = mi.Float([0.2, -0.5, 0.7, 0.4])
    parameters['primitive_center_y'] = mi.Float([-0.2, 0, 0.2, -0.1, 0.1, 0.3])
    if zero_weights:
        parameters['xz_logits'] = mi.Float([0, -np.inf, -np.inf, 0])
        parameters['y_logits'] = mi.Float([0, -np.inf, -np.inf, -np.inf, 0, -np.inf])
        parameters['group_opacity'] = mi.Float([0, 0.8])
    if tilt:
        parameters['group_tilt_x'] = mi.Float([0.11, -0.08])
        parameters['group_tilt_z'] = mi.Float([0.05, 0.15])
    if per_xz_y_weights:
        parameters['y_logits'] = mi.Float([0, 1, 2, 3, 1, 0, 2, 0, 1, 0, 2, 1])
    factors = FactorizedGaussianColumn(parameters, 2, 3, per_xz_y_weights=per_xz_y_weights)
    factors.init_albedo = 0.4
    scene_dict = create_scene_dict_from_primitives(-1, 0, use_columns_representation=True, columns=factors, extent=2.5)
    save_model(Path(directory), mi.load_dict(scene_dict), 0, columns=factors, use_factorized_columns_representation=True)
    asset = Path(directory) / 'optimized_asset_pyr0'
    return factors, scene_dict, asset, asset / 'data' / 'root.primitives_pyr0.ply'


class FactorizedColumnPlyTests(unittest.TestCase):
    def test_compact_tables_and_render_round_trip(self):
        # store R + R*J + R*K factors, with no expanded geometry or logits in the file.
        with tempfile.TemporaryDirectory() as directory:
            factors, _, asset, path = save_factors(directory)
            ply = plyfile.PlyData.read(path, mmap=False)
            self.assertEqual([element.name for element in ply.elements], ['metadata', 'group', 'xz', 'y'])
            self.assertEqual([len(ply[name].data) for name in ('metadata', 'group', 'xz', 'y')], [1, 2, 4, 6])
            self.assertEqual(int(ply['metadata'].data['format_version'][0]), 3)
            self.assertFalse(list(asset.rglob('*.npy')))
            loaded = load_ellipsoid_ply(path, use_factorized_columns_representation=True)
            np.testing.assert_allclose(loaded['xz_weight'].reshape(2, 2).sum(axis=1), 1)
            np.testing.assert_allclose(loaded['y_weight'].reshape(2, 3).sum(axis=1), 1)
            np.testing.assert_allclose(loaded['group_opacity'], [0.4, 0.8])

            # preserve factor dimensions while counting expanded render primitives.
            info = detect_asset_info(asset, use_factorized_columns_representation=True)
            self.assertEqual(info.factorized_group_shapes[0], (2, 2, 3))
            self.assertEqual(info.num_primitives[0], 12)
            geometry = load_pyramid_level(info, 0, extent=info.extents[0], use_asset_albedo=True)
            self.assertEqual(geometry['type'], 'ellipsoidsmesh')
            self.assertNotIn('primitives_per_column', geometry)
            self.assertEqual(geometry['extent'], 2.5)
            centers, scales, quaternions, weights = factors.expand()
            for name, expected in (('centers', centers.numpy().T), ('scales', scales.numpy().T),
                                   ('quaternions', quaternions.numpy().T), ('opacities', weights.numpy().reshape(-1, 1))):
                np.testing.assert_allclose(np.asarray(geometry[name]), expected, rtol=2e-6, atol=1e-7)
            np.testing.assert_allclose(np.asarray(geometry['albedo']), 0.4)
            scene = mi.load_dict({'type': 'scene', 'primitives': geometry})
            self.assertEqual(mi.traverse(scene)['primitives.opacities'].shape, (12,))

    def test_tilted_ply_round_trip_and_geometry_restriction(self):
        # save local angles and reconstruct tilted centers and quaternions.
        with tempfile.TemporaryDirectory() as directory:
            factors, _, asset, path = save_factors(directory, tilt=True)
            ply = plyfile.PlyData.read(path, mmap=False)
            self.assertEqual(int(ply['metadata'].data['format_version'][0]), 4)
            self.assertEqual(ply['group'].data.dtype.names, ('opacity', 'tilt_x', 'tilt_z'))
            info = detect_asset_info(asset, use_factorized_columns_representation=True)
            self.assertEqual(info.fgc_tilt_levels, {0})
            geometry = load_pyramid_level(info, 0)
            centers, _, quaternions, _ = factors.expand()
            np.testing.assert_allclose(np.asarray(geometry['centers']), centers.numpy().T, atol=1e-7)
            np.testing.assert_allclose(np.asarray(geometry['quaternions']), quaternions.numpy().T, atol=1e-7)
            mi.load_dict({'type': 'scene', 'primitives': geometry})
            with self.assertRaisesRegex(ValueError, 'per-Gaussian traversal'):
                detect_asset_info(asset, use_factorized_columns_representation=True, use_fgc_bvh=True)

    def test_shared_ply_initializes_identical_per_xz_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            shared, _, _, path = save_factors(directory, zero_weights=True, tilt=True)
            factors = load_ellipsoid_ply(path, use_factorized_columns_representation=True)
            expanded_weights = FactorizedGaussianColumn.from_ply_factors(factors, per_xz_y_weights=True)
            for expected, actual in zip(shared.expand(), expanded_weights.expand()):
                np.testing.assert_allclose(actual.numpy(), expected.numpy(), atol=1e-7, rtol=1e-6)

    def test_per_xz_height_weight_ply_round_trip(self):
        for tilt in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                factors, _, asset, path = save_factors(directory, tilt=tilt, per_xz_y_weights=True)
                ply = plyfile.PlyData.read(path, mmap=False)
                self.assertEqual(int(ply['metadata'].data['format_version'][0]), 5)
                self.assertEqual(len(ply['y'].data), 6)
                self.assertEqual(len(ply['xz_y'].data), 12)
                loaded = load_ellipsoid_ply(path, use_factorized_columns_representation=True)
                np.testing.assert_allclose(loaded['y_weight'].reshape(4, 3).sum(axis=1), 1.0, atol=1e-7)
                info = detect_asset_info(asset, use_factorized_columns_representation=True)
                self.assertEqual(info.fgc_per_xz_y_weight_levels, {0})
                if tilt:
                    with self.assertRaisesRegex(ValueError, 'per-Gaussian traversal'):
                        detect_asset_info(asset, use_factorized_columns_representation=True, use_fgc_bvh=True)
                else:
                    grouped = detect_asset_info(asset, use_factorized_columns_representation=True, use_fgc_bvh=True)
                    entry = load_pyramid_level(grouped, 0)
                    marginal = (loaded['xz_weight'].reshape(2, 2, 1) * loaded['y_weight'].reshape(2, 2, 3)).sum(axis=1)
                    np.testing.assert_allclose(np.asarray(entry['fgc_y'])[:, 2], marginal.ravel())
                geometry = load_pyramid_level(info, 0)
                for key, values in zip(('centers', 'scales', 'quaternions', 'opacities'), factors.expand()):
                    np.testing.assert_allclose(np.asarray(geometry[key]).ravel(), values.numpy().T.ravel(), atol=1e-7, rtol=1e-6)

    def test_common_transforms_and_arbitrary_subset(self):
        # apply existing world, opacity, albedo and subset processing after expansion.
        with tempfile.TemporaryDirectory() as directory:
            factors, _, asset, _ = save_factors(directory)
            info = detect_asset_info(asset, use_factorized_columns_representation=True)
            geometry = load_pyramid_level(info, 0, primitive_subset=slice(1, 7), world_scale=2,
                                           opacity_scale=3, albedo_rgb=[0.2, 0.4, 0.6], albedo_scale=0.5)
            centers, scales, _, weights = factors.expand()
            np.testing.assert_allclose(np.asarray(geometry['centers']), centers.numpy().T[1:7] * 2)
            np.testing.assert_allclose(np.asarray(geometry['scales']), scales.numpy().T[1:7] * 2)
            np.testing.assert_allclose(np.asarray(geometry['opacities']).ravel(), weights.numpy()[1:7] * 3, rtol=2e-6)
            np.testing.assert_allclose(np.asarray(geometry['albedo']), np.tile([0.1, 0.2, 0.3], (6, 1)))

    @unittest.skipUnless(mi.variant().startswith('cuda'), 'FGC BVH requires CUDA')
    def test_grouped_render_preserves_factor_order_and_transmission(self):
        # compare an fgc asset through the default and grouped render paths.
        with tempfile.TemporaryDirectory() as directory:
            factors, original, asset, _ = save_factors(directory)
            default = detect_asset_info(asset, use_factorized_columns_representation=True)
            grouped = detect_asset_info(asset, use_factorized_columns_representation=True, use_fgc_bvh=True)
            original['sensor'] = {'type': 'orthographic', 'to_world': mi.ScalarTransform4f().look_at(
                origin=[0, 0, -3], target=[0, 0, 0], up=[0, 1, 0]),
                'film': {'type': 'hdrfilm', 'width': 8, 'height': 8, 'rfilter': {'type': 'box'}}}

            # check the compact buffers and the expanded integration attributes.
            baseline = load_pyramid_level(default, 0, extent=2.5, world_scale=2)
            geometry = load_pyramid_level(grouped, 0, extent=2.5, world_scale=2)
            self.assertEqual((geometry['type'], geometry['primitives_per_column']), ('ellipsoids', 6))
            self.assertEqual((geometry['fgc_xz_count'], geometry['fgc_y_count']), (2, 3))
            self.assertEqual((geometry['fgc_xz'].shape, geometry['fgc_y'].shape), ((4, 5), (6, 3)))
            y_factors = np.asarray(geometry['fgc_y'])
            np.testing.assert_allclose(y_factors[:, 0], factors.parameters['primitive_center_y'].numpy() * 2)
            np.testing.assert_allclose(y_factors[:, 1], factors.parameters['primitive_scale_y'].numpy() * 2)
            y_logits = factors.parameters['y_logits'].numpy().reshape(2, 3)
            weights = np.exp(y_logits)
            np.testing.assert_allclose(y_factors[:, 2].reshape(2, 3), weights / weights.sum(axis=1, keepdims=True))
            np.testing.assert_allclose(np.asarray(geometry['opacities']), np.asarray(baseline['opacities']))
            second_group = load_pyramid_level(grouped, 0, world_scale=2, primitive_subset=slice(6, 12))
            np.testing.assert_allclose(np.asarray(second_group['fgc_xz']), np.asarray(geometry['fgc_xz'])[2:])
            np.testing.assert_allclose(np.asarray(second_group['fgc_y']), y_factors[3:])

            # compare the same analytic support with one bound per primitive or group.
            baseline['type'] = 'ellipsoids'
            baseline.pop('shell')
            scenes = [mi.load_dict(dict(original, primitives_pyr0=entry)) for entry in (baseline, geometry)]
            self.assertEqual([scene.shapes()[0].primitive_count() for scene in scenes], [12, 2])
            images = [np.asarray(mi.render(scene, seed=0, spp=1)) for scene in scenes]
            np.testing.assert_allclose(images[1], images[0], rtol=4e-5, atol=4e-6)

    @unittest.skipUnless(mi.variant().startswith('cuda'), 'FGC BVH requires CUDA')
    def test_grouped_free_flight_matches_expanded_gaussians(self):
        for per_xz_y_weights in (False, True):
            with self.subTest(per_xz_y_weights=per_xz_y_weights):
                self._check_grouped_free_flight(per_xz_y_weights)

    def _check_grouped_free_flight(self, per_xz_y_weights):
        # compare identical expanded primitive ids with one analytic bound per primitive or group.
        with tempfile.TemporaryDirectory() as directory:
            _, _, asset, _ = save_factors(directory, per_xz_y_weights=per_xz_y_weights)
            options = {'use_factorized_columns_representation': True}
            info = detect_asset_info(asset, **options)
            grouped = detect_asset_info(asset, use_fgc_bvh=True, **options)
            xz_grouped = detect_asset_info(asset, use_fgc_xz_bvh=True, **options)
            extents = np.linspace(2.4, 3.6, info.num_primitives[0], dtype=np.float32)
            entries = [load_pyramid_level(layout, 0, extent=extents) for layout in (info, grouped, xz_grouped)]
            entries[0]['type'] = 'ellipsoids'
            entries[0].pop('shell')

            # keep the same logical y buffers with fewer children per proxy.
            scenes = [mi.load_dict({'type': 'scene', 'primitives': geometry}) for geometry in entries]
            self.assertEqual([scene.shapes()[0].primitive_count() for scene in scenes], [12, 2, 4])
            np.testing.assert_array_equal(entries[1]['fgc_y'].numpy(), entries[2]['fgc_y'].numpy())
            subset = load_pyramid_level(xz_grouped, 0, primitive_subset=slice(6, 12))
            np.testing.assert_array_equal(subset['fgc_y'].numpy(), entries[2]['fgc_y'].numpy()[3:])

            # cover vertical, oblique, side, interior, restarted and clipped rays.
            seeds = mi.UInt32(np.arange(256, dtype=np.uint32) + 17)
            cases = (
                ((-0.3, -2, -0.2), (0, 1, 0), 10., 0., True),
                ((-0.48, -2, -0.11), (0.10, 1, -0.05), 10., 0., True),
                ((0.2, 0.2, -2), (0, 0, 1), 10., 0., True),
                ((-0.3, -0.2, -0.2), (0, 1, 0), 10., 0., True),
                ((-0.3, -2, -0.2), (0, 1, 0), 10., 2.02, True),
                ((-0.3, -2, -0.2), (0, 1, 0), 0.5, 0., False),
                ((2, -2, 0), (0, 1, 0), 10., 0., False),
            )
            for origin, direction, maxt, restart, has_events in cases:
                with self.subTest(origin=origin, direction=direction, maxt=maxt, restart=restart):
                    direction = np.asarray(direction, dtype=np.float32) / np.linalg.norm(direction)
                    ray = mi.Ray3f(mi.Point3f(*origin), mi.Vector3f(*direction.tolist()))
                    ray.maxt = maxt
                    # compare sample distances, original child ids, and deterministic optical depth.
                    expected, *results = (scene.ray_sample_ellipsoids(ray, seeds, mi.Float(restart)) for scene in scenes)
                    valid = np.isfinite(expected[0].numpy())
                    self.assertEqual(bool(valid.any()), has_events)
                    for actual in results:
                        np.testing.assert_allclose(actual[0].numpy(), expected[0].numpy(), rtol=4e-5, atol=4e-6)
                        np.testing.assert_array_equal(actual[2].numpy()[valid], expected[2].numpy()[valid])
                    flag = int(mi.RayFlags.TransmittanceEllipsoids)
                    tau, *other_tau = (scene.ray_transmittance_ellipsoids(ray, mi.UInt32(0), flag).numpy() for scene in scenes)
                    np.testing.assert_allclose(other_tau, np.broadcast_to(tau, (2, *tau.shape)), rtol=4e-5, atol=4e-6)

    @unittest.skipUnless(mi.variant().startswith('cuda'), 'FGC grid sampling requires CUDA')
    def test_grid_free_flight_matches_finite_gaussian_cdf(self):
        for per_xz_y_weights in (False, True):
            with self.subTest(per_xz_y_weights=per_xz_y_weights):
                self._check_grid_free_flight(per_xz_y_weights)

    def _check_grid_free_flight(self, per_xz_y_weights):
        # use a vertical ray so all truncated gaussian integrals have an analytic reference.
        with tempfile.TemporaryDirectory() as directory:
            _, _, asset, _ = save_factors(directory, per_xz_y_weights=per_xz_y_weights)
            info = detect_asset_info(asset, use_factorized_columns_representation=True, use_fgc_grid_sampling=True)
            geometry = load_pyramid_level(info, 0, extent=2.5, opacity_scale=0.09)
            scene = mi.load_dict({'type': 'scene', 'primitives': geometry})
            self.assertEqual(geometry['fgc_grid'].shape, (2, 54))

            # keep the xz point fixed while the ray crosses several y supports.
            ray = mi.Ray3f(mi.Point3f(-0.3, -0.6, -0.2), mi.Vector3f(0, 1, 0))
            ray.maxt = 1.2
            seeds = mi.UInt32(np.arange(65536, dtype=np.uint32) + 11)
            sampled, _, _, _ = scene.ray_sample_ellipsoids(ray, seeds, mi.Float(0))
            distances = sampled.numpy()
            centers, scales, quat, opacity = (np.asarray(geometry[key]) for key in ('centers', 'scales', 'quaternions', 'opacities'))

            # integrate the finite y intervals of the child ellipsoids hit by the fixed xz point.
            dx, dz = -0.3 - centers[:, 0], -0.2 - centers[:, 2]
            cosine, sine = 1.0 - 2.0 * quat[:, 1] ** 2, 2.0 * quat[:, 1] * quat[:, 3]
            q_xz = ((cosine * dx - sine * dz) / scales[:, 0]) ** 2 + ((sine * dx + cosine * dz) / scales[:, 2]) ** 2
            radius = np.sqrt(np.maximum(6.25 - q_xz, 0.0)) * scales[:, 1]
            start = np.maximum(-0.6, centers[:, 1] - radius)
            mass = opacity.ravel() * np.exp(-0.5 * q_xz) / (2.0 * np.pi * scales[:, 0] * scales[:, 2])
            for t in (0.35, 0.52, 0.66, 1.2):
                end = np.minimum(-0.6 + t, centers[:, 1] + radius)
                lower = (start - centers[:, 1]) / (np.sqrt(2) * scales[:, 1])
                upper = (np.maximum(end, start) - centers[:, 1]) / (np.sqrt(2) * scales[:, 1])
                tau = sum(m * (erf(b) - erf(a)) * 0.5 for m, a, b in zip(mass, lower, upper))
                self.assertAlmostEqual(float(np.mean(distances < t)), -np.expm1(-tau), delta=0.012)

    def test_zero_weights(self):
        # represent exact zero factors with negative infinity logits when loading.
        with tempfile.TemporaryDirectory() as directory:
            factors, _, asset, _ = save_factors(directory, zero_weights=True)
            info = detect_asset_info(asset, use_factorized_columns_representation=True)
            geometry = load_pyramid_level(info, 0)
            weights = np.asarray(geometry['opacities']).ravel()
            self.assertTrue(np.isfinite(weights).all())
            np.testing.assert_allclose(weights, factors.expand()[3].numpy())

    def test_render_matches_expanded_scene(self):
        # compare actual transmission renders of the original and reloaded Gaussian mixtures.
        with tempfile.TemporaryDirectory() as directory:
            _, original, asset, _ = save_factors(directory)
            info = detect_asset_info(asset, use_factorized_columns_representation=True)
            restored = dict(original)
            restored['primitives_pyr0'] = load_pyramid_level(info, 0, extent=2.5, use_asset_albedo=True)
            sensor = {'type': 'orthographic', 'to_world': mi.ScalarTransform4f().look_at(
                origin=[0, 0, -3], target=[0, 0, 0], up=[0, 1, 0]),
                'film': {'type': 'hdrfilm', 'width': 8, 'height': 8, 'rfilter': {'type': 'box'}},
                'sampler': {'type': 'independent', 'sample_count': 1}}
            original['sensor'] = restored['sensor'] = sensor
            images = [np.asarray(mi.render(mi.load_dict(scene), seed=0, spp=1)) for scene in (original, restored)]
            self.assertGreater(float(np.ptp(images[0])), 0.01)
            np.testing.assert_allclose(images[1], images[0], rtol=2e-5, atol=2e-6)

    def test_corrupt_weights_and_wrong_flags(self):
        # reject invalid physical factors and mismatched representation requests.
        with tempfile.TemporaryDirectory() as directory:
            _, _, asset, path = save_factors(directory)
            with self.assertRaisesRegex(ValueError, 'vertex'):
                load_ellipsoid_ply(path)
            with self.assertRaisesRegex(ValueError, 'Choose either'):
                detect_asset_info(asset, use_columns_representation=True, use_factorized_columns_representation=True)
            ply = plyfile.PlyData.read(path, mmap=False)
            ply['xz'].data['weight'][0] = 4
            ply.write(path)
            with self.assertRaisesRegex(ValueError, 'normalized'):
                load_ellipsoid_ply(path, use_factorized_columns_representation=True)

    def test_ordinary_gaussian_format(self):
        # keep the original vertex writer, decoder and geometry selection unchanged.
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'data'
            folder.mkdir()
            path = folder / 'root.primitives_pyr0.ply'
            data = {'centers': np.zeros((1, 3)), 'scales': np.full((1, 3), 0.2),
                    'quaternions': np.array([[0, 0, 0, 1]]), 'opacities': np.array([[0.3]])}
            ellipsoid_dict_to_ply(data, ['opacities'], path)
            loaded = load_ellipsoid_ply(path)
            np.testing.assert_allclose(loaded['scales'], 0.2)
            geometry = load_pyramid_level(detect_asset_info(directory), 0)
            self.assertEqual(geometry['type'], 'ellipsoidsmesh')
            np.testing.assert_allclose(np.asarray(geometry['opacities']), 0.3)

    def test_render_cli_flag(self):
        from gfields.render import parse_args

        # expose compact FGC loading through the standard rendering entry point.
        with patch('sys.argv', ['gfields.render', 'example', '--use_factorized_columns_representation']):
            self.assertTrue(parse_args().use_factorized_columns_representation)


if __name__ == '__main__':
    unittest.main()
