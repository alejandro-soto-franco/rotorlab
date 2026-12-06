# rotorlab-ga

Const-generic geometric algebra (GA) core of the [rotorlab](https://github.com/alejandro-soto-franco/rotorlab) animation engine.

[![crates.io](https://img.shields.io/crates/v/rotorlab-ga.svg)](https://crates.io/crates/rotorlab-ga)
[![docs.rs](https://img.shields.io/docsrs/rotorlab-ga)](https://docs.rs/rotorlab-ga)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](../LICENSE-APACHE)

## Contents of 0.0.1

- `Algebra` trait (const-generic over signature `(P, Q, R)`)
- `Multivector<A: Algebra>`, the common multivector type
- PGA3 (`Pga3`, signature `(3, 0, 1)`) with 16 blades, geometric, outer and inner products, reverse, dual and grade projection
- `pga3::Motor`, `pga3::Rotor` and `pga3::Translator` newtypes with closed-form `exp` and `log`
- `pga3::point`, `pga3::line_through`, `pga3::plane_through` constructors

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
