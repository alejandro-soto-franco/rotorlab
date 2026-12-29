# rotorlab

Maths-animation engine for explainer videos. It is written in Rust, uses a const-generic geometric-algebra core and renders with raw Vulkan.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE-APACHE)

The independently released `rotorlab-ga` core supports PGA2, PGA3 and PGA4. The Vulkan animation engine remains on its separate prerelease track.

## Crates

| Crate | Contents |
|---|---|
| [`rotorlab-ga`](rotorlab-ga/) | Const-generic geometric algebra: PGA3 multivectors, motors, and geometric, outer and inner products. It does no I/O and needs no GPU. |
| `rotorlab` (0.1) | Animation engine with a Vulkan render path, scene graph, FFmpeg encoding and LaTeX text. |

## License

Apache-2.0. See [LICENSE-APACHE](LICENSE-APACHE) and [NOTICE](NOTICE).
