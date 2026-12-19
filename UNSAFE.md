# Unsafe Residue Ledger — `funcfield`

`funcfield` enforces `#![forbid(unsafe_code)]` across the entire library (`src/`)
and benchmark suite (`benches/`). All finite-field SIMD kernels live in `fgf`
(`X2`), dense linear algebra in `gfm`, polynomial arithmetic in `poly-ring`,
`Fq[x]`-module reduction in `polymat`, and order-domain structures in
`order-domain`.

## Test-Only Residue

| File | Item | Purpose & Safety Proof |
| --- | --- | --- |
| `tests/zero_alloc.rs` | `CountingAllocator` (`#[allow(unsafe_code)]`) | Global `GlobalAlloc` wrapper forwarding `alloc`/`dealloc` directly to `std::alloc::System` while incrementing an atomic allocation counter for steady-state zero-allocation verification (`A4`). |
