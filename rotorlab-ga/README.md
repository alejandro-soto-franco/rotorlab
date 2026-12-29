# rotorlab-ga

Const-generic geometric algebra (GA) core of the [rotorlab](https://github.com/alejandro-soto-franco/rotorlab) animation engine.

[![crates.io](https://img.shields.io/crates/v/rotorlab-ga.svg)](https://crates.io/crates/rotorlab-ga)
[![docs.rs](https://img.shields.io/docsrs/rotorlab-ga)](https://docs.rs/rotorlab-ga)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../LICENSE-APACHE)

## Geometric algebra core

- `Algebra` trait (const-generic over signature `(P, Q, R)`)
- `Multivector<A: Algebra>`, the common multivector type
- PGA2, PGA3 and PGA4 with geometric, outer, symmetric grade-difference inner products, explicit left/right contractions, reverse, metric-independent complement and grade projection
- `pga3::Motor`, `pga3::Rotor` and `pga3::Translator` newtypes with closed-form `exp` and `log`
- `pga3::point`, `pga3::line_through`, `pga3::plane_through` constructors

## Product conventions

For homogeneous grades r and s, `inner` selects grade |r-s|; `left_contract` selects s-r only when r <= s and `right_contract` selects r-s only when r >= s. These are grade projections of the geometric product, without reversion. All extend bilinearly. Metric-independent left and right complements remain inverse maps in degenerate PGA. Exhaustive independent word-reduction tests cover all 1,344 ordered basis pairs of the three shipped algebras.

An independent release receipt replays the signs of all 37,376 ordered basis triples with [Tarskian](https://github.com/alejandro-soto-franco/tarskian) checked integer arithmetic. This verifies these finite algebraic identities, not arbitrary floating-point computations or the renderer. The checked runtime is not a dependency of the GA core.

## Soundness

`Multivector<A>` implements `bytemuck::Pod` through two manual `unsafe impl` blocks with inline safety arguments. The crate has no other unsafe code. `cargo miri test` checks it in CI.

## Quick example

```rust
use rotorlab_ga::pga3::{self, Pga3};
use rotorlab_ga::Algebra;

// Two PGA3 points and the line through them.
let p = pga3::point(0.0, 0.0, 0.0);
let q = pga3::point(1.0, 0.0, 0.0);
let _line = pga3::line_through(p, q);

// The PGA3 signature.
assert_eq!(Pga3::SIGNATURE, (3, 0, 1));
assert_eq!(Pga3::N_BLADES, 16);
```

## License

Apache-2.0.
