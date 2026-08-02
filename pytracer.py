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
