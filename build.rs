use std::env;
use std::path::Path;
use std::process::Command;

fn compile_runtime(
    rustc: &str,
    out_dir: &Path,
    source: &Path,
    name: &str,
    target: &str,
    print_result: bool,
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
        .arg("cfg(test)");
    if print_result {
        command.arg("--cfg").arg("sang_print_result");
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

fn main() {
    println!("cargo:rerun-if-changed=src/v2/runtime_freestanding.rs");
    println!("cargo:rerun-if-changed=src/v2/string_search.rs");
    println!("cargo:rerun-if-changed=src/v2/buffer.rs");
    println!("cargo:rerun-if-changed=src/v2/cpu.rs");
    println!("cargo:rerun-if-changed=src/v2/parallel.rs");
    println!("cargo:rerun-if-changed=src/v2/parallel_native.rs");
    println!("cargo:rerun-if-env-changed=RUSTC");
    let out_dir = Path::new(&env::var_os("OUT_DIR").expect("OUT_DIR")).to_path_buf();
    let rustc = env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let source = Path::new("src/v2/runtime_freestanding.rs");
    for print_result in [true, false] {
        compile_runtime(
            &rustc,
            &out_dir,
            source,
            "linux",
            "x86_64-unknown-linux-gnu",
            print_result,
        );
        compile_runtime(
            &rustc,
            &out_dir,
            source,
            "windows",
            "x86_64-pc-windows-gnu",
            print_result,
        );
    }
}
