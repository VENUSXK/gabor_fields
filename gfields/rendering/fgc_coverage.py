"""Build hardware mesh proxies for FGC point coverage."""

def fgc_coverage_geometry(primitives, y_count):
    # reuse the original geometry tensors and keep the same expanded child indices.
    names = ('centers', 'scales', 'quaternions', 'extent', 'opacities', 'albedo')
    geometry = {name: primitives[name] for name in names}
    geometry.update(type='ellipsoidsmesh', shell='fgc_xz_plane', fgc_y_count=y_count, visibility_mask=0x80)
    return geometry
