"""Warp GPU kernels of the field builder (§3.3.2): one closest-point query on the mesh BVH per
lattice node. The distance is unsigned."""

_WARP = {'init': False}


def warp_setup():
    """Import Warp and compile the kernels on first use."""
    if _WARP['init']:
        return _WARP
    import warp as wp
    wp.config.quiet = True
    wp.init()

    @wp.kernel
    def k_col(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), fcol: wp.array(dtype=wp.vec3),
              out: wp.array(dtype=wp.vec4), md: float):
        # out = (distance, r, g, b): distance to the closest surface point and the color of its face
        i = wp.tid(); p = pts[i]
        q = wp.mesh_query_point_no_sign(mesh, p, md)
        if q.result:
            d = wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v))
            c = fcol[q.face]
            out[i] = wp.vec4(d, c[0], c[1], c[2])
        else:
            out[i] = wp.vec4(md, 0.0, 0.0, 0.0)

    @wp.kernel
    def k_col_bary(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3), vcol: wp.array(dtype=wp.vec3),
                   out: wp.array(dtype=wp.vec4), md: float):
        # same, with the color interpolated from the three vertex colors of the closest face
        # (Warp convention: p = u*v0 + v*v1 + (1-u-v)*v2)
        i = wp.tid(); p = pts[i]
        q = wp.mesh_query_point_no_sign(mesh, p, md)
        if q.result:
            d = wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v))
            i0 = wp.mesh_get_index(mesh, q.face * 3 + 0)
            i1 = wp.mesh_get_index(mesh, q.face * 3 + 1)
            i2 = wp.mesh_get_index(mesh, q.face * 3 + 2)
            w2 = 1.0 - q.u - q.v
            c = q.u * vcol[i0] + q.v * vcol[i1] + w2 * vcol[i2]
            out[i] = wp.vec4(d, c[0], c[1], c[2])
        else:
            out[i] = wp.vec4(md, 0.0, 0.0, 0.0)

    @wp.kernel
    def k_grad(mesh: wp.uint64, pts: wp.array(dtype=wp.vec3),
               outg: wp.array(dtype=wp.vec3), md: float):
        # gradient of the unsigned distance: the unit vector from the closest surface point to p
        i = wp.tid(); p = pts[i]
        q = wp.mesh_query_point_no_sign(mesh, p, md)
        if q.result:
            diff = p - wp.mesh_eval_position(mesh, q.face, q.u, q.v)
            L = wp.length(diff)
            if L > 1e-8:
                outg[i] = diff / L
            else:
                outg[i] = wp.vec3(0.0, 0.0, 1.0)
        else:
            outg[i] = wp.vec3(0.0, 0.0, 1.0)

    _WARP.update(init=True, wp=wp, k_col=k_col, k_col_bary=k_col_bary, k_grad=k_grad)
    return _WARP
