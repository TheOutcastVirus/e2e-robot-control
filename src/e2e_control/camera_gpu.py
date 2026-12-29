"""The simulator's CV camera for many matches at once, on the GPU.

MuJoCo Warp ray-casts the scene, on the GPU's ray-tracing cores where OptiX
can use them (seven times as fast; the same image to 1 pixel in 1000) and in
software elsewhere. It also says which geom each pixel shows, and the
kernels here apply camera.ExposureModel to it: the short exposure, the light
bars' real brightness, and their glow. That model stays the reference.
"""

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp
from tr_simulation_mujoco.camera import _ENCODE_STEPS, _TO_SRGB, BLOOM_LOBES, GLOW_SCALE, ExposureModel

_STEPS = wp.constant(float(_ENCODE_STEPS - 1))


@wp.func
def _bar(seen: wp.array2d[wp.vec2i], team: wp.array[int], swapped: wp.array[bool], w: int, pixel: int) -> int:
    """The colour of the light bar a pixel shows, or -1."""
    geom = seen[w, pixel][0]
    if geom < 0 or team[geom] < 0:
        return -1
    return wp.where(swapped[w], 1 - team[geom], team[geom])


@wp.kernel
def _light(swapped: wp.array[bool], colours: wp.array2d[wp.vec3], out: wp.array2d[wp.vec3]):
    """What each light source gives off; the light bars' also falls on what is around them."""
    w, k = wp.tid()
    out[w, k] = colours[wp.where(swapped[w], 1, 0), k]


@wp.kernel
def _bars(seen: wp.array2d[wp.vec2i], team: wp.array[int], swapped: wp.array[bool], radiance: wp.array[wp.vec3],
          width: int, height: int, source: wp.array3d[wp.vec3]):
    """The light bars' mean radiance over each block of GLOW_SCALE x GLOW_SCALE pixels."""
    w, y, x = wp.tid()
    total = wp.vec3()
    for i in range(GLOW_SCALE):
        for j in range(GLOW_SCALE):
            row, column = y * GLOW_SCALE + i, x * GLOW_SCALE + j
            if row < height and column < width:
                bar = _bar(seen, team, swapped, w, row * width + column)
                if bar >= 0:
                    total += radiance[bar]
    source[w, y, x] = total / float(GLOW_SCALE * GLOW_SCALE)


@wp.func
def _mirror(k: int, count: int) -> int:
    """Past an edge, back inside it, without repeating the edge itself."""
    return (count - 1) - wp.abs((count - 1) - wp.abs(k))


@wp.kernel
def _blur(source: wp.array3d[wp.vec3], weights: wp.array[float], down: bool, out: wp.array3d[wp.vec3]):
    w, y, x = wp.tid()
    radius = weights.shape[0] - 1
    total = weights[0] * source[w, y, x]
    for k in range(1, radius + 1):
        if down:
            a = source[w, _mirror(y - k, source.shape[1]), x]
            b = source[w, _mirror(y + k, source.shape[1]), x]
        else:
            a = source[w, y, _mirror(x - k, source.shape[2])]
            b = source[w, y, _mirror(x + k, source.shape[2])]
        total += weights[k] * (a + b)
    out[w, y, x] = total


@wp.func
def _between(glow: wp.array3d[wp.vec3], w: int, y: float, x: float) -> wp.vec3:
    """Bilinear, clamped at the edges."""
    y = wp.clamp(y, 0.0, float(glow.shape[1] - 1))
    x = wp.clamp(x, 0.0, float(glow.shape[2] - 1))
    y0, x0 = int(y), int(x)
    y1, x1 = wp.min(y0 + 1, glow.shape[1] - 1), wp.min(x0 + 1, glow.shape[2] - 1)
    fy, fx = y - float(y0), x - float(x0)
    return ((1.0 - fy) * ((1.0 - fx) * glow[w, y0, x0] + fx * glow[w, y0, x1])
            + fy * ((1.0 - fx) * glow[w, y1, x0] + fx * glow[w, y1, x1]))


@wp.kernel
def _expose(drawn: wp.array2d[wp.uint32], seen: wp.array2d[wp.vec2i], team: wp.array[int], swapped: wp.array[bool],
            radiance: wp.array[wp.vec3], linear: wp.array[float], encode: wp.array[wp.uint8],
            near: wp.array3d[wp.vec3], wide: wp.array3d[wp.vec3], lobes: wp.vec2, image: wp.array4d[wp.uint8]):
    w, y, x = wp.tid()
    pixel = y * image.shape[2] + x
    packed = drawn[w, pixel]
    light = wp.vec3(linear[int((packed >> wp.uint32(16)) & wp.uint32(255))],
                    linear[int((packed >> wp.uint32(8)) & wp.uint32(255))],
                    linear[int(packed & wp.uint32(255))])
    if lobes[0] + lobes[1] > 0.0:
        v = (float(y) + 0.5) / float(GLOW_SCALE) - 0.5
        u = (float(x) + 0.5) / float(GLOW_SCALE) - 0.5
        light += lobes[0] * _between(near, w, v, u) + lobes[1] * _between(wide, w, v, u)
    bar = _bar(seen, team, swapped, w, pixel)
    if bar >= 0:
        light = radiance[bar]
    for c in range(3):
        image[w, y, x, c] = encode[int(wp.clamp(light[c], 0.0, 1.0) * _STEPS)]


class BatchCamera:
    """`image` (matches x height x width x RGB, uint8) after each capture().
    `swapped`: the matches where the two robots have each other's colour."""

    def __init__(self, sim, cfg, model, data, shadows=False):
        """sim: the simulator's Simulation; model and data: its MuJoCo Warp ones.
        shadows: draw them, as the simulator does. They take about 30% off the
        speed, and at the real camera's exposure are hard to see."""
        self.model, self.data, worlds = model, data, data.nworld
        width, height = self.width, self.height = cfg.cv_resolution_x, cfg.cv_resolution_y
        self.context = mjw.create_render_context(
            sim.model, nworld=worlds, cam_res=(width, height), render_rgb=True, render_depth=False, render_seg=True,
            cam_active=["front"], use_shadows=shadows, backend="optix")
        exposure = ExposureModel(cfg, sim.lightbar_geoms)
        team = np.full(sim.model.ngeom, -1)
        for geom, name in sim.lightbar_geoms.items():
            team[geom] = exposure.teams.index(name)
        self._team, self.swapped = wp.array(team, dtype=int), wp.zeros(worlds, dtype=bool)
        # The robots are alike, so each light of one has its match on the other.
        lights = sim.model.body_rootid[sim.model.light_bodyid]
        mine, theirs = (np.flatnonzero(lights == sim.model.body_rootid[robot.body]) for robot in sim.robots)
        self._lights = []
        for name in ("light_diffuse", "light_specular"):
            colours = np.repeat(getattr(sim.model, name)[None], 2, axis=0)
            colours[1, mine], colours[1, theirs] = colours[0, theirs], colours[0, mine]
            setattr(model, name, wp.zeros((worlds, sim.model.nlight), dtype=wp.vec3))
            self._lights.append((wp.array(colours, dtype=wp.vec3), getattr(model, name)))
        self._radiance = wp.array(np.array(exposure.radiance), dtype=wp.vec3)
        self._linear = wp.array(exposure.linear_lut.ravel(), dtype=float)
        self._encode = wp.array(_TO_SRGB, dtype=wp.uint8)
        small = (worlds, -(-height // GLOW_SCALE), -(-width // GLOW_SCALE))
        self._source, self._across = wp.zeros(small, dtype=wp.vec3), wp.zeros(small, dtype=wp.vec3)
        self._glows = [wp.zeros(small, dtype=wp.vec3) for _ in BLOOM_LOBES]
        self._weights = []
        for _, sigma in BLOOM_LOBES:
            sigma = max(sigma * height / GLOW_SCALE, .5)
            weights = np.exp(-np.arange(max(1, round(4 * sigma)) + 1) ** 2 / (2 * sigma ** 2))
            self._weights.append(wp.array(weights / (weights[0] + 2 * weights[1:].sum()), dtype=float))
        self._lobes = wp.vec2(*(weight * exposure.bloom for weight, _ in BLOOM_LOBES))
        self.image = wp.zeros((worlds, height, width, 3), dtype=wp.uint8)

    def capture(self):
        """Draw every match from its data's current poses (mjw.kinematics).
        Not for a captured graph: OptiX cannot be recorded in one."""
        context, small = self.context, self._source.shape
        for colours, out in self._lights:
            wp.launch(_light, out.shape, [self.swapped, colours, out])
        mjw.camlight(self.model, self.data)
        mjw.refit_bvh(self.model, self.data, context)
        mjw.render(self.model, self.data, context)
        if self._lobes[0] + self._lobes[1] > 0:
            wp.launch(_bars, small, [context.seg_data, self._team, self.swapped, self._radiance, self.width, self.height,
                                     self._source])
            for weights, glow in zip(self._weights, self._glows):
                wp.launch(_blur, small, [self._source, weights, False, self._across])
                wp.launch(_blur, small, [self._across, weights, True, glow])
        wp.launch(_expose, self.image.shape[:3],
                  [context.rgb_data, context.seg_data, self._team, self.swapped, self._radiance, self._linear,
                   self._encode, *self._glows, self._lobes, self.image])
