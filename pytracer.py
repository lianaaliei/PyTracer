"""
PyTracer
========
A physically-based Monte Carlo path tracer, built completely from scratch.

No rendering library. No OpenGL. No "ray tracing API." This simulates how
light actually behaves — bouncing off diffuse surfaces, reflecting off
metal, refracting through glass — using nothing but vector math and random
sampling, exactly like the renderers used in film VFX and "Ray Tracing in
One Weekend"-style path tracers, but entirely hand-built:

  - Vectorized ray-sphere intersection (every pixel's ray tested at once)
  - Lambertian diffuse scattering (cosine-weighted hemisphere sampling)
  - Metallic reflection with adjustable roughness ("fuzz")
  - Dielectric refraction (real Snell's law + Schlick's Fresnel
    approximation) for glass — including total internal reflection
  - Soft shadows and global illumination that EMERGE naturally from Monte
    Carlo sampling — there is no explicit shadow-ray or light-sampling code,
    it's a consequence of the physics
  - Defocus blur (a real thin-lens camera model, not a Photoshop blur)
  - Progressive multi-sample anti-aliasing with gamma-correct accumulation

Usage:
    python pytracer.py --width 480 --height 320 --samples 64 --out render
    python pytracer.py --animate --frames 48 --samples 12 --out orbit
"""

import argparse
import math

import numpy as np
from PIL import Image

rng = np.random.default_rng(7)


# ---------------------------------------------------------------------------
# Vector helpers (operate on (N,3) arrays — every ray in the image at once)
# ---------------------------------------------------------------------------
def normalize(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def reflect(v, n):
    return v - 2 * dot(v, n)[:, None] * n


def refract(uv, n, etai_over_etat):
    cos_theta = np.minimum(dot(-uv, n), 1.0)
    r_out_perp = etai_over_etat[:, None] * (uv + cos_theta[:, None] * n)
    r_out_parallel = -np.sqrt(np.maximum(0.0, 1.0 - dot(r_out_perp, r_out_perp)))[:, None] * n
    return r_out_perp + r_out_parallel


def schlick(cosine, ref_idx):
    r0 = ((1 - ref_idx) / (1 + ref_idx)) ** 2
    return r0 + (1 - r0) * (1 - cosine) ** 5


def random_unit_vectors(n):
    z = rng.uniform(-1, 1, n)
    a = rng.uniform(0, 2 * math.pi, n)
    r = np.sqrt(np.maximum(0, 1 - z * z))
    return np.stack([r * np.cos(a), r * np.sin(a), z], axis=-1)


def random_in_unit_disk(n):
    r = np.sqrt(rng.uniform(0, 1, n))
    a = rng.uniform(0, 2 * math.pi, n)
    return np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n)], axis=-1)


# ---------------------------------------------------------------------------
# Scene primitives
# ---------------------------------------------------------------------------
class Sphere:
    def __init__(self, center, radius, material):
        self.center = np.array(center, dtype=float)
        self.radius = radius
        self.material = material  # dict: type, albedo, fuzz, ior, emission


def intersect_spheres(origins, dirs, spheres, t_min=0.001, t_max=1e9):
    n = origins.shape[0]
    best_t = np.full(n, t_max)
    best_idx = np.full(n, -1)

    for i, sph in enumerate(spheres):
        oc = origins - sph.center
        a = np.sum(dirs * dirs, axis=-1)
        half_b = np.sum(oc * dirs, axis=-1)
        c = np.sum(oc * oc, axis=-1) - sph.radius ** 2
        disc = half_b ** 2 - a * c
        valid = disc > 0
        sqrt_d = np.sqrt(np.maximum(disc, 0))

        root1 = (-half_b - sqrt_d) / a
        root2 = (-half_b + sqrt_d) / a

        use1 = valid & (root1 > t_min) & (root1 < best_t)
        best_t = np.where(use1, root1, best_t)
        best_idx = np.where(use1, i, best_idx)

        use2 = valid & ~use1 & (root2 > t_min) & (root2 < best_t)
        best_t = np.where(use2, root2, best_t)
        best_idx = np.where(use2, i, best_idx)

    return best_t, best_idx


# ---------------------------------------------------------------------------
# Path tracing core
# ---------------------------------------------------------------------------
def sky_color(dirs):
    t = 0.5 * (dirs[:, 1] + 1.0)
    top = np.array([0.55, 0.72, 1.0])
    bottom = np.array([1.0, 1.0, 1.0])
    return bottom[None, :] * (1 - t[:, None]) + top[None, :] * t[:, None]


def trace(origins, dirs, spheres, max_depth=8):
    n = origins.shape[0]
    radiance = np.zeros((n, 3))
    throughput = np.ones((n, 3))
    active = np.ones(n, dtype=bool)

    cur_o, cur_d = origins.copy(), dirs.copy()

    for depth in range(max_depth):
        if not active.any():
            break
        idxs = np.where(active)[0]
        o, d = cur_o[idxs], cur_d[idxs]

        t, hit_idx = intersect_spheres(o, d, spheres)
        missed_local = hit_idx == -1

        if missed_local.any():
            miss_global = idxs[missed_local]
            radiance[miss_global] += throughput[miss_global] * sky_color(d[missed_local])
            active[miss_global] = False

        hit_local_mask = ~missed_local
        if not hit_local_mask.any():
            continue
        hit_global = idxs[hit_local_mask]
        o_hit, d_hit, t_hit, sidx_hit = o[hit_local_mask], d[hit_local_mask], t[hit_local_mask], hit_idx[hit_local_mask]
        points = o_hit + t_hit[:, None] * d_hit

        for si, sph in enumerate(spheres):
            m = sidx_hit == si
            if not m.any():
                continue
            g = hit_global[m]
            p = points[m]
            d_in = normalize(d_hit[m])
            normal = normalize(p - sph.center)
            front_face = dot(d_in, normal) < 0
            n_out = np.where(front_face[:, None], normal, -normal)

            mat = sph.material
            if mat["type"] == "emissive":
                radiance[g] += throughput[g] * np.array(mat["emission"])
                active[g] = False
                continue

            elif mat["type"] == "diffuse":
                new_dir = normalize(n_out + random_unit_vectors(len(g)))
                throughput[g] *= np.array(mat["albedo"])[None, :]
                cur_o[g] = p + 1e-4 * n_out
                cur_d[g] = new_dir

            elif mat["type"] == "metal":
                refl = reflect(d_in, n_out)
                fuzz = mat.get("fuzz", 0.0)
                new_dir = normalize(refl + fuzz * random_unit_vectors(len(g)))
                good = dot(new_dir, n_out) > 0
                throughput[g] *= np.array(mat["albedo"])[None, :]
                cur_o[g] = p + 1e-4 * n_out
                cur_d[g] = new_dir
                active[g[~good]] = False

            elif mat["type"] == "dielectric":
                ior = mat["ior"]
                etai_over_etat = np.where(front_face, 1.0 / ior, ior)
                unit_d = d_in
                cos_theta = np.minimum(dot(-unit_d, n_out), 1.0)
                sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta ** 2))
                cannot_refract = etai_over_etat * sin_theta > 1.0
                reflect_prob = schlick(cos_theta, ior)
                will_reflect = cannot_refract | (rng.uniform(0, 1, len(g)) < reflect_prob)

                refracted = refract(unit_d, n_out, etai_over_etat)
                reflected = reflect(unit_d, n_out)
                new_dir = np.where(will_reflect[:, None], reflected, refracted)
                new_dir = normalize(new_dir)

                offset = np.where(will_reflect[:, None], n_out, -n_out)
                cur_o[g] = p + 1e-4 * offset
                cur_d[g] = new_dir
                # glass tint (near-clear)
                throughput[g] *= np.array(mat.get("albedo", [1.0, 1.0, 1.0]))[None, :]

    return radiance


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
class Camera:
    def __init__(self, look_from, look_at, vup, vfov, aspect, aperture, focus_dist):
        theta = math.radians(vfov)
        h = math.tan(theta / 2)
        viewport_h = 2.0 * h
        viewport_w = aspect * viewport_h

        self.w = normalize((look_from - look_at)[None, :])[0]
        self.u = normalize(np.cross(vup, self.w)[None, :])[0]
        self.v = np.cross(self.w, self.u)

        self.origin = look_from
        self.horizontal = focus_dist * viewport_w * self.u
        self.vertical = focus_dist * viewport_h * self.v
        self.lower_left = (self.origin - self.horizontal / 2 - self.vertical / 2
                            - focus_dist * self.w)
        self.lens_radius = aperture / 2

    def get_rays(self, s, t):
        n = len(s)
        rd = self.lens_radius * random_in_unit_disk(n)
        offset = self.u[None, :] * rd[:, 0:1] + self.v[None, :] * rd[:, 1:2]
        origins = self.origin[None, :] + offset
        dirs = (self.lower_left[None, :] + s[:, None] * self.horizontal[None, :]
                + t[:, None] * self.vertical[None, :] - origins)
        return origins, normalize(dirs)


# ---------------------------------------------------------------------------
# Scene setup
# ---------------------------------------------------------------------------
def build_scene():
    return [
        Sphere([0, -1000, 0], 1000, {"type": "diffuse", "albedo": [0.5, 0.5, 0.55]}),
        Sphere([-2.2, 1.0, 0], 1.0, {"type": "diffuse", "albedo": [0.85, 0.2, 0.3]}),
        Sphere([0.0, 1.0, 0], 1.0, {"type": "dielectric", "ior": 1.5}),
        Sphere([0.0, 1.0, 0], -0.92, {"type": "dielectric", "ior": 1.5}),  # hollow glass shell
        Sphere([2.2, 1.0, 0], 1.0, {"type": "metal", "albedo": [0.9, 0.75, 0.35], "fuzz": 0.05}),
        Sphere([-1.0, 0.4, 1.9], 0.4, {"type": "metal", "albedo": [0.8, 0.85, 0.9], "fuzz": 0.25}),
        Sphere([1.1, 0.35, 2.1], 0.35, {"type": "diffuse", "albedo": [0.25, 0.65, 0.4]}),
        Sphere([4.2, 2.6, -1.5], 1.1, {"type": "emissive", "emission": [4.5, 4.2, 3.6]}),
    ]


def render_frame(width, height, samples, cam, spheres, max_depth=8):
    ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    xs = xs.astype(float).flatten()
    ys = ys.astype(float).flatten()
    n_pixels = width * height

    accum = np.zeros((n_pixels, 3))
    for s in range(samples):
        su = (xs + rng.uniform(0, 1, n_pixels)) / (width - 1)
        sv = 1.0 - (ys + rng.uniform(0, 1, n_pixels)) / (height - 1)
        origins, dirs = cam.get_rays(su, sv)
        col = trace(origins, dirs, spheres, max_depth=max_depth)
        accum += col
        print(f"    sample {s + 1}/{samples}", end="\r")
    print()

    color = accum / samples
    color = np.clip(color, 0, 1)
    color = np.sqrt(color)  # gamma 2.0
    img = (color * 255).astype(np.uint8).reshape(height, width, 3)
    return Image.fromarray(img)


def main():
    parser = argparse.ArgumentParser(description="PyTracer — a from-scratch Monte Carlo path tracer")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=320)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--out", default="render")
    parser.add_argument("--animate", action="store_true")
    parser.add_argument("--frames", type=int, default=48)
    args = parser.parse_args()

    spheres = build_scene()
    aspect = args.width / args.height

    if args.animate:
        frames = []
        radius, look_h = 7.5, 1.6
        for f in range(args.frames):
            angle = f / args.frames * 2 * math.pi
            look_from = np.array([radius * math.cos(angle), look_h, radius * math.sin(angle)])
            cam = Camera(look_from, np.array([0.0, 0.8, 0.0]), np.array([0.0, 1.0, 0.0]),
                         28, aspect, aperture=0.08, focus_dist=7.5)
            print(f"Frame {f + 1}/{args.frames}")
            img = render_frame(args.width, args.height, args.samples, cam, spheres, args.depth)
            frames.append(img)
        gif_path = f"{args.out}.gif"
        frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=80, loop=0)
        print(f"Saved {gif_path}")
    else:
        look_from = np.array([0.0, 1.8, 8.0])
        cam = Camera(look_from, np.array([0.0, 0.9, 0.0]), np.array([0.0, 1.0, 0.0]),
                     30, aspect, aperture=0.06, focus_dist=8.0)
        print(f"Rendering {args.width}x{args.height} @ {args.samples} samples, depth {args.depth}")
        img = render_frame(args.width, args.height, args.samples, cam, spheres, args.depth)
        png_path = f"{args.out}.png"
        img.save(png_path)
        print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
