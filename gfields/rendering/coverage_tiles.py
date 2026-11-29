"""Bound the per-lane coverage buffer during high-resolution renders."""

from math import isqrt

import mitsuba as mi
import numpy as np


def render_coverage_tiles(scene, camera, spp, max_overlaps, buffer_bytes=2**31):
    # budget two uint32 values per overlap and include the reconstruction filter border.
    film = camera.film()
    width, height = map(int, film.crop_size())
    offset_x, offset_y = map(int, film.crop_offset())
    border = film.rfilter().border_size()
    sample_border = border if film.sample_border() else 0
    max_pixels = buffer_bytes // (8 * max_overlaps * spp)
    if (width + 2 * sample_border) * (height + 2 * sample_border) <= max_pixels:
        return mi.render(scene, sensor=camera, spp=spp, seed=0)

    # render overlapping crops and copy only their interiors to the final image.
    halo = 0 if sample_border else border
    tile_side = isqrt(max_pixels) - 2 * (halo + sample_border)
    if tile_side < 1:
        raise ValueError('Coverage buffer budget is too small for one pixel at the requested spp and max_overlaps')
    params = mi.traverse(camera)
    integrator = scene.integrator()
    seed = 0
    image = None
    print(f'Rendering in up to {tile_side}×{tile_side} pixel tiles at {spp} spp')

    # size one shared buffer for the largest crop in this frame.
    crop_side = tile_side + 2 * halo
    crop_width = min(width, crop_side) + 2 * sample_border
    crop_height = min(height, crop_side) + 2 * sample_border
    integrator._coverage_tile_lanes = crop_width * crop_height * spp
    integrator._ah_buf = None
    try:
        for y in range(0, height, tile_side):
            end_y = min(y + tile_side, height)
            top, bottom = max(0, y - halo), min(height, end_y + halo)
            for x in range(0, width, tile_side):
                end_x = min(x + tile_side, width)
                left, right = max(0, x - halo), min(width, end_x + halo)

                # keep the projection of the full camera and render this crop only.
                params['film.crop_offset'] = mi.ScalarPoint2u(offset_x + left, offset_y + top)
                params['film.crop_size'] = mi.ScalarVector2u(right - left, bottom - top)
                params.update()
                crop = mi.render(scene, sensor=camera, spp=spp, seed=seed).numpy()
                seed += 1

                # keep half-open tile interiors so each output pixel is written once.
                if image is None:
                    image = np.empty((height, width, crop.shape[2]), dtype=crop.dtype)
                image[y:end_y, x:end_x] = crop[y - top:end_y - top, x - left:end_x - left]
    finally:
        # release the frame's scratch after the last evaluated tile.
        integrator._coverage_tile_lanes = 0
        integrator._ah_buf = None
        integrator._ah_slot_addr = None
        params['film.crop_offset'] = mi.ScalarPoint2u(offset_x, offset_y)
        params['film.crop_size'] = mi.ScalarVector2u(width, height)
        params.update()

    return mi.TensorXf(image)
