//! The module a page loads imports nothing at all, and its memory grows to 4 GiB.
//!
//! The one reason this host targets `wasm32-unknown-unknown` with a raw C ABI rather than
//! `wasm32-wasip1`, as the engine of `sbmlsim-core` has to, is that there is no C to link here
//! and therefore nothing to import: a page instantiates the module with an empty import object
//! and needs neither a WASI shim nor a memory of its own. An import which appears is that
//! property lost, and a loader which passes `{}` would fail with a `LinkError` instead.
//!
//! The memory the module exports is the one every call runs in, and the whole address space of
//! wasm32 is 4 GiB: a maximum below that, of a link argument or of a toolchain default, would be
//! a batch which fails out of memory on a machine with the memory to answer it.
//!
//! The model of this test is `wasm_has_no_imports` of `crates/mathlib/tests/values.rs` of
//! `sbmlsim-core`.

use std::path::{Path, PathBuf};

/// Where `cargo build --target wasm32-unknown-unknown --release` puts the module.
fn module_path() -> PathBuf {
    let target = std::env::var("CARGO_TARGET_DIR").unwrap_or_else(|_| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .to_string_lossy()
            .into_owned()
    });
    Path::new(&target).join("wasm32-unknown-unknown/release/pkpdutils_wasm.wasm")
}

/// The section ids of a wasm module, in the order a module carries them.
const IMPORT_SECTION: u8 = 2;
const MEMORY_SECTION: u8 = 5;

/// The pages of 64 KiB of the whole address space of wasm32, 4 GiB.
const MAX_MEMORY_PAGES: usize = 65536;

/// Read one LEB128 unsigned integer, and how many bytes it took.
fn leb128(bytes: &[u8]) -> Option<(usize, usize)> {
    let mut value = 0usize;
    let mut shift = 0;
    for (at, byte) in bytes.iter().enumerate() {
        value |= usize::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Some((value, at + 1));
        }
        shift += 7;
        if shift > 63 {
            return None;
        }
    }
    None
}

/// The body of the section `id` of a module, `None` when it carries none.
fn section(module: &[u8], id: u8) -> Option<&[u8]> {
    assert_eq!(&module[..4], b"\0asm", "no wasm magic");
    let mut at = 8;
    while at < module.len() {
        let (len, read) = leb128(&module[at + 1..]).expect("a section length");
        let body = at + 1 + read;
        if module[at] == id {
            return Some(&module[body..body + len]);
        }
        at = body + len;
    }
    None
}

/// The module `cargo build` wrote, `None` with the reason printed when it is not built.
fn module() -> Option<Vec<u8>> {
    let path = module_path();
    if !path.exists() {
        println!(
            "skipped: {} is not built, run\n  cargo build -p pkpdutils-wasm --release \
             --no-default-features --target wasm32-unknown-unknown",
            path.display()
        );
        return None;
    }
    Some(std::fs::read(&path).expect("the module"))
}

#[test]
fn the_module_imports_nothing() {
    let Some(module) = module() else {
        return;
    };
    match section(&module, IMPORT_SECTION).map(<[u8]>::len) {
        None => (),
        // an empty section is a section of one zero byte, the count of its entries
        Some(1) => (),
        Some(len) => panic!(
            "{} carries an import section of {len} bytes; a page instantiates this module with \
             an empty import object",
            module_path().display()
        ),
    }
}

#[test]
fn the_memory_of_the_module_grows_to_4_gib() {
    let Some(module) = module() else {
        return;
    };
    let memories = section(&module, MEMORY_SECTION).expect("the module defines its memory");
    let (count, read) = leb128(memories).expect("the count of the memories");
    assert_eq!(count, 1, "one memory");
    // the limits of a memory: a flag byte, whose bit 0 says a maximum follows the minimum and
    // whose bit 1 says the memory is shared, the minimum and then the maximum, in pages
    let limits = &memories[read..];
    let flags = limits[0];
    assert_eq!(flags & 0b10, 0, "the memory is not shared");
    let (minimum, read) = leb128(&limits[1..]).expect("the minimum");
    assert!(minimum < MAX_MEMORY_PAGES, "a minimum of {minimum} pages");
    if flags & 0b1 == 1 {
        let (maximum, _) = leb128(&limits[1 + read..]).expect("the maximum");
        assert_eq!(
            maximum, MAX_MEMORY_PAGES,
            "the memory stops at {maximum} pages, short of the 4 GiB of wasm32"
        );
    }
}
