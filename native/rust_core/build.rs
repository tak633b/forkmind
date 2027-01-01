use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let native_dir = manifest_dir.parent().unwrap();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // 1. Compile Objective-C Metal bridges (zero external crates, direct Metal.framework)
    let bridge_src = manifest_dir.join("src/metal_bridge.m");
    let glimmer_src = manifest_dir.join("src/glimmer_engine.m");
    let bridge_obj = out_dir.join("metal_bridge.o");
    let glimmer_obj = out_dir.join("glimmer_engine.o");
    let bridge_lib = out_dir.join("libmetal_bridge.a");

    println!("cargo:rerun-if-changed={}", bridge_src.display());
    println!("cargo:rerun-if-changed={}", glimmer_src.display());
    println!("cargo:rerun-if-changed={}", native_dir.join("lib/libforkmind_blood.a").display());

    for (src, obj) in [(&bridge_src, &bridge_obj), (&glimmer_src, &glimmer_obj)] {
        let status = Command::new("clang")
            .args(["-c", "-O3", "-fobjc-arc", src.to_str().unwrap(), "-o", obj.to_str().unwrap()])
            .status()
            .expect("failed to invoke clang");
        assert!(status.success(), "clang failed compiling {}", src.display());
    }

    let status = Command::new("ar")
        .args(["rcs", bridge_lib.to_str().unwrap(), bridge_obj.to_str().unwrap(), glimmer_obj.to_str().unwrap()])
        .status()
        .expect("failed to invoke ar");
    assert!(status.success(), "ar failed creating libmetal_bridge.a");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=metal_bridge");

    // 2. Link Blood 0.0.29 staticlib (libforkmind_blood.a)
    println!("cargo:rustc-link-search=native={}", native_dir.join("lib").display());
    println!("cargo:rustc-link-lib=static=forkmind_blood");

    // 3. Link Apple Metal & Foundation frameworks + system SQLite3 (Ontology Memory)
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
    println!("cargo:rustc-link-lib=sqlite3");
}
