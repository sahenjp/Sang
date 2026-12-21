use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn compile_runtime(
    rustc: &str,
    out_dir: &Path,
    source: &Path,
    name: &str,
    target: &str,
    print_result: bool,
    inflate_kernels: bool,
) {
    let output = out_dir.join(format!(
        "sang-v2-runtime-{name}-{}.o",
        if print_result { "print" } else { "bytes" }
    ));
    let mut command = Command::new(rustc);
    command
        .arg("--edition=2021")
        .arg("--crate-type=lib")
        .arg("--emit=obj")
        .arg("-C")
        .arg("panic=abort")
        .arg("-C")
        .arg("opt-level=2")
        .arg("-C")
        .arg("relocation-model=static")
        .arg("-C")
        .arg("codegen-units=1")
        .arg("--check-cfg")
        .arg("cfg(sang_print_result)")
        .arg("--check-cfg")
        .arg("cfg(sang_inflate_aot)")
        .arg("--check-cfg")
        .arg("cfg(sang_inflate_jit)")
        .arg("--check-cfg")
        .arg("cfg(test)");
    if print_result {
        command.arg("--cfg").arg("sang_print_result");
    }
    if inflate_kernels {
        command.arg("--cfg").arg("sang_inflate_aot");
    }
    let status = command
        .arg("--target")
        .arg(target)
        .arg(source)
        .arg("-o")
        .arg(&output)
        .status()
        .unwrap_or_else(|error| panic!("failed to start rustc for {target}: {error}"));
    assert!(
        status.success(),
        "freestanding runtime compilation failed for {target} ({name})"
    );
    assert!(
        output.is_file(),
        "rustc did not produce {}",
        output.display()
    );
}

/// First available C compiler from the usual suspects.
fn find_c_compiler() -> Option<&'static str> {
    ["clang", "cc", "gcc"]
        .into_iter()
        .find(|candidate| Command::new(candidate).arg("--version").output().is_ok())
}

/// Compiles the freestanding DEFLATE kernel with renamed symbols, either as
/// the portable x86-64 baseline or as the AVX2/BMI2 variant, optionally PIC
/// for linking into the (PIE) compiler binary itself. Every object must
/// stay free of undefined (libc) symbols; the runtime dispatches with
/// CPUID so the AVX2 code never executes on older CPUs.
fn compile_inflate_kernel(
    cc: &str,
    out_dir: &Path,
    source: &Path,
    name: &str,
    avx2: bool,
    pic: bool,
) -> PathBuf {
    let output = out_dir.join(format!(
        "sang-v2-inflate-{name}{}.o",
        if pic { "-pic" } else { "" }
    ));
    let (raw, raw_ex, strerror) = if avx2 {
        (
            "sang_inflate_raw_avx2",
            "sang_inflate_raw_ex_avx2",
            "sang_inflate_strerror_avx2",
        )
    } else {
        (
            "sang_inflate_raw_scalar",
            "sang_inflate_raw_ex_scalar",
            "sang_inflate_strerror_scalar",
        )
    };
    let mut command = Command::new(cc);
    command
        .arg("-ffreestanding")
        .arg("-fno-stack-protector")
        .arg("-fno-asynchronous-unwind-tables")
        .arg("-fno-unwind-tables")
        .arg("-fno-ident")
        .arg(if pic { "-fPIC" } else { "-fno-pie" })
        .arg("-mno-red-zone")
        .arg("-O3")
        .arg("-c")
        .arg(source)
        .arg("-I")
        .arg(source.parent().expect("kernel source has a directory"))
        .arg(format!("-Dsang_inflate_raw={raw}"))
        .arg(format!("-Dsang_inflate_raw_ex={raw_ex}"))
        .arg(format!("-Dsang_inflate_strerror={strerror}"))
        .arg("-o")
        .arg(&output);
    if cc == "clang" {
        // Pin the output format even when cross-building the compiler.
        command.arg("--target=x86_64-unknown-linux-gnu");
    }
    if avx2 {
        command.arg("-mavx2").arg("-mbmi2");
    }
    let status = command
        .status()
        .unwrap_or_else(|error| panic!("failed to start {cc} for the inflate kernel: {error}"));
    assert!(
        status.success(),
        "freestanding inflate kernel compilation failed ({name})"
    );
    assert!(
        output.is_file(),
        "{cc} did not produce {}",
        output.display()
    );
    verify_no_undefined_symbols(&output);
    output
}

/// Asserts via nm that a freestanding object references no external symbols.
fn verify_no_undefined_symbols(object: &Path) {
    let Some(nm) = ["nm", "llvm-nm"]
        .into_iter()
        .find(|candidate| Command::new(candidate).arg("--version").output().is_ok())
    else {
        println!(
            "cargo:warning=no nm found; skipping undefined-symbol check for {}",
            object.display()
        );
        return;
    };
    let output = Command::new(nm)
        .arg("--undefined-only")
        .arg(object)
        .output()
        .expect("failed to run nm");
    assert!(output.status.success(), "nm failed on {}", object.display());
    let stdout = String::from_utf8_lossy(&output.stdout);
    let undefined: Vec<&str> = stdout
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    assert!(
        undefined.is_empty(),
        "freestanding object {} has undefined symbols: {undefined:?}",
        object.display()
    );
}

fn main() {
    println!("cargo:rerun-if-changed=src/v2/runtime_freestanding.rs");
    println!("cargo:rerun-if-changed=src/v2/string_search.rs");
    println!("cargo:rerun-if-changed=src/v2/buffer.rs");
    println!("cargo:rerun-if-changed=src/v2/cpu.rs");
    println!("cargo:rerun-if-changed=src/v2/parallel.rs");
    println!("cargo:rerun-if-changed=src/v2/parallel_native.rs");
    println!("cargo:rerun-if-changed=bench/deflate/inflate_avx2.c");
    println!("cargo:rerun-if-changed=bench/deflate/inflate_avx2.h");
    println!("cargo:rerun-if-env-changed=RUSTC");
    let out_dir = Path::new(&env::var_os("OUT_DIR").expect("OUT_DIR")).to_path_buf();
    let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".into());

    // Build the freestanding DEFLATE kernel objects first: whether they
    // exist decides the inflate cfgs everywhere, so the JIT host, the
    // embedded AOT objects and the runtime object stay consistent.
    let kernel = Path::new("bench/deflate/inflate_avx2.c");
    let host_is_linux_x86_64 = env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("x86_64");
    let kernels = find_c_compiler().map(|cc| {
        // Non-PIC pair embedded for standalone ELF outputs; PIC pair linked
        // into the compiler binary so the JIT shares the same kernels.
        let scalar = compile_inflate_kernel(cc, &out_dir, kernel, "scalar", false, false);
        let avx2 = compile_inflate_kernel(cc, &out_dir, kernel, "avx2", true, false);
        let scalar_pic = compile_inflate_kernel(cc, &out_dir, kernel, "scalar", false, true);
        let avx2_pic = compile_inflate_kernel(cc, &out_dir, kernel, "avx2", true, true);
        (scalar, avx2, scalar_pic, avx2_pic)
    });
    let kernels_built = kernels.is_some();
    println!("cargo:rustc-check-cfg=cfg(sang_inflate_aot)");
    println!("cargo:rustc-check-cfg=cfg(sang_inflate_jit)");
    if kernels_built {
        // The embedded objects are passed to the AOT linker for Linux ELF.
        println!("cargo:rustc-cfg=sang_inflate_aot");
    }

    let source = Path::new("src/v2/runtime_freestanding.rs");
    for print_result in [true, false] {
        compile_runtime(
            &rustc,
            &out_dir,
            source,
            "linux",
            "x86_64-unknown-linux-gnu",
            print_result,
            kernels_built,
        );
        compile_runtime(
            &rustc,
            &out_dir,
            source,
            "windows",
            "x86_64-pc-windows-gnu",
            print_result,
            false,
        );
    }

    // The same kernel objects back the JIT host: the compiler binary links
    // them so `sangc v2 run` and `sangc v2 build` share one dispatch path.
    // Without a C compiler (or off Linux) the runtime stub reports an error
    // code instead, so nothing here may leave undefined symbols behind.
    if kernels_built && host_is_linux_x86_64 {
        let (_, _, scalar_pic, avx2_pic) = kernels.expect("kernels built");
        println!("cargo:rustc-cfg=sang_inflate_jit");
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        if Command::new("ar").arg("--version").output().is_ok() {
            let archive = out_dir.join("libsang_inflate.a");
            let _ = fs::remove_file(&archive);
            let status = Command::new("ar")
                .arg("crus")
                .arg(&archive)
                .arg(&scalar_pic)
                .arg(&avx2_pic)
                .status()
                .expect("failed to start ar");
            assert!(
                status.success(),
                "ar failed to build the inflate kernel archive"
            );
            println!("cargo:rustc-link-lib=static=sang_inflate");
        } else {
            // Object files are always linked in full, no archive needed.
            for object in [&scalar_pic, &avx2_pic] {
                println!("cargo:rustc-link-arg={}", object.display());
            }
        }
    } else if host_is_linux_x86_64 {
        println!(
            "cargo:warning=no C compiler found; inflate_raw reports an unsupported error code"
        );
    }
}
