# Miri verification log

| Date | Toolchain | Test target | Result |
|------|-----------|-------------|--------|
| 2026-05-08 | nightly-x86_64-unknown-linux-gnu (rustc 1.96.0-nightly) | `cargo +nightly miri test -p rotorlab-ga --lib` | clean (17 lib tests pass under Miri) |

Miri finds the two `unsafe impl bytemuck::Pod` and `bytemuck::Zeroable` blocks
in `src/multivector.rs` sound under stacked borrows and tree borrows. It
detects no undefined behaviour.
