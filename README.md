# rotorlab

![Rust · Geometric algebra](https://img.shields.io/badge/Rust-Geometric%20algebra-26675f?style=flat-square)

Rotorlab uses geometric algebra to describe motion in mathematical animations. The standalone `rotorlab-ga` crate supports PGA2, PGA3 and PGA4. The Vulkan renderer has its own prerelease schedule.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE-APACHE)

## Crates

- [`rotorlab-ga`](rotorlab-ga/) · Const-generic geometric algebra: PGA3 multivectors, motors, and geometric, outer and inner products. It does no I/O and needs no GPU.
- `rotorlab` (0.1) · Animation engine with a Vulkan render path, scene graph, FFmpeg encoding and LaTeX text.

## License

Apache-2.0. See [LICENSE-APACHE](LICENSE-APACHE) and [NOTICE](NOTICE).
