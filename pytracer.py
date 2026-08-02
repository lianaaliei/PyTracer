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
