# ✨ PyTracer — A Physically-Based Path Tracer From Scratch

A real Monte Carlo path tracer — the same core algorithm behind Pixar's RenderMan and every physically-based renderer used in film VFX — built completely from scratch in Python. No rendering library, no OpenGL, no ray-tracing API. Just vector math, random sampling, and the actual physics of light.

## What's really happening in this render
- **Vectorized ray-sphere intersection** — every pixel's ray is tested against the scene simultaneously via the quadratic formula, not looped one at a time
- **Lambertian diffuse scattering** — cosine-weighted random hemisphere sampling, the real math behind matte surfaces
- **Metal reflection** with adjustable roughness ("fuzz") for brushed vs. mirror-polish looks
- **Glass refraction** — real Snell's law bending of light plus **Schlick's Fresnel approximation** deciding reflect-vs-refract per ray, including total internal reflection
- **Soft shadows and global illumination** that are *not* separately coded — they fall straight out of tracing thousands of random light paths per pixel and averaging
- **Defocus blur** from an actual thin-lens camera model (aperture + focus distance), not a post-process blur
- **Gamma-correct multi-sample anti-aliasing**

## Run it

```bash
pip install numpy pillow

# Single high-quality render
python pytracer.py --width 480 --height 320 --samples 64 --depth 8 --out hero_render

# Orbiting camera animation
python pytracer.py --animate --frames 48 --samples 14 --width 240 --height 160 --out orbit
```

More samples = less noise, longer render. More depth = more light bounces (needed for glass to look right).

## Why it's cool
Every material you see — the frosted-looking noise on the matte spheres, the crisp mirror on the gold ball, the way the glass sphere bends and inverts the world behind it — is the direct result of the same physical light-transport equation real film renderers solve. Nothing is faked or pre-textured; it's genuinely simulated, one random light path at a time.
