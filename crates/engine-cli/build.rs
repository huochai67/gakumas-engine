use std::env;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // clap's unoptimized GkbenchCmd::augment_subcommands alone needs >1 MiB.
    // Reserve address space on the entry thread, not committed pages on every search worker.
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
        && env::var("OPT_LEVEL").as_deref() == Ok("0")
    {
        println!("cargo:rustc-link-arg-bin=gakumas=/STACK:4194304");
    }
}
