//! Records the rustflags the crate is compiled with, so an installed wheel can show that
//! `.cargo/config.toml`'s loop alignment reached its build: an exported `RUSTFLAGS`
//! replaces the config's flags without an error.

fn main() {
    // Cargo passes the flags to build scripts separated by 0x1f.
    let flags = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    println!(
        "cargo:rustc-env=TORCHALG_RUSTFLAGS={}",
        flags.replace('\x1f', " ")
    );
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
}
