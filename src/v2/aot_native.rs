//! Direct native AOT backend: MIR is lowered to Cranelift IR by the shared
//! `cranelift_backend` lowering and emitted as a relocatable ELF or COFF
//! object. The in-process static linker combines it with a freestanding
//! runtime object; no part of the program is turned into C and no external
//! compiler or linker is invoked.

mod dwarf;

use super::cranelift_backend::{self, Backend};
use super::error::{Error, Result};
use super::mir::MirProgram;
use cranelift_codegen::ir::{types, InstBuilder};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{default_libcall_names, DataDescription, Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};
use std::collections::HashMap;
use std::ffi::CString;
use target_lexicon::Triple;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildTarget {
    LinuxX86_64,
    WindowsX86_64,
}

impl BuildTarget {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "linux-x86_64" | "x86_64-linux" | "x86_64-linux-gnu" => Some(Self::LinuxX86_64),
            "windows-x86_64" | "x86_64-windows" | "x86_64-windows-gnu" => Some(Self::WindowsX86_64),
            _ => None,
        }
    }

    pub fn infer(output: &std::path::Path) -> Self {
        if output
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("exe"))
        {
            Self::WindowsX86_64
        } else {
            Self::LinuxX86_64
        }
    }

    fn triple(self) -> &'static str {
        match self {
            Self::LinuxX86_64 => "x86_64-unknown-linux-gnu",
            Self::WindowsX86_64 => "x86_64-pc-windows-gnu",
        }
    }

    pub fn object_format(self) -> super::linker::TargetFormat {
        match self {
            Self::LinuxX86_64 => super::linker::TargetFormat::Elf,
            Self::WindowsX86_64 => super::linker::TargetFormat::Pe,
        }
    }
}

/// The freestanding runtime calls this symbol.
const ENTRY_SYMBOL: &str = "sang_v2_main";

impl Backend for ObjectModule {
    fn cstr_address(
        &mut self,
        builder: &mut FunctionBuilder<'_>,
        value: &CString,
    ) -> Result<cranelift_codegen::ir::Value> {
        let mut data = DataDescription::new();
        data.define(value.as_bytes_with_nul().to_vec().into_boxed_slice());
        let id = self
            .declare_anonymous_data(false, false)
            .map_err(|e| Error::new(format!("Cranelift data declaration failed: {e}")))?;
        self.define_data(id, &data)
            .map_err(|e| Error::new(format!("Cranelift data definition failed: {e}")))?;
        let global = self.declare_data_in_func(id, builder.func);
        Ok(builder.ins().symbol_value(types::I64, global))
    }
}

fn object_symbol(name: &str) -> (String, Linkage) {
    if name == "main" {
        (ENTRY_SYMBOL.to_owned(), Linkage::Export)
    } else {
        // Keep every other Sang function private to this object.
        (format!("sang_v2_fn_{name}"), Linkage::Local)
    }
}

/// Lowers the whole program into a relocatable object image.
pub fn compile_object(program: &MirProgram) -> Result<Vec<u8>> {
    compile_with_sources(program, &[], BuildTarget::LinuxX86_64, false)
}

pub(super) fn compile_with_sources(
    program: &MirProgram,
    sources: &[super::modules::DebugSource],
    target: BuildTarget,
    native: bool,
) -> Result<Vec<u8>> {
    // MIR retains pre-optimization calls but omits unused declarations.
    // Check these before user names can bind to internal or OS symbols.
    const COMPAT: &[&str] = &[
        "memcpy", "memmove", "memset", "memcmp", "bcmp", "strlen", "abs", "labs", "strcmp", "puts",
        "getpid",
    ];
    for name in program.externs.keys() {
        if !COMPAT.contains(&name.as_str()) {
            return Err(Error::new(format!("unresolved extern C symbol {name}")));
        }
    }
    let mut flags = settings::builder();
    for (name, value) in [
        ("use_colocated_libcalls", "false"),
        // Outputs have fixed load addresses, so direct static relocations
        // avoid a GOT wherever the target architecture permits it.
        ("is_pic", "false"),
        (
            "opt_level",
            if sources.is_empty() { "speed" } else { "none" },
        ),
    ] {
        flags
            .set(name, value)
            .map_err(|e| Error::new(format!("Cranelift setting failed: {e}")))?;
    }
    if !sources.is_empty() {
        flags
            .set("preserve_frame_pointers", "true")
            .map_err(|e| Error::new(format!("Cranelift setting failed: {e}")))?;
    }
    let triple = target
        .triple()
        .parse::<Triple>()
        .map_err(|e| Error::new(format!("invalid Cranelift target triple: {e}")))?;
    let mut isa_builder = cranelift_codegen::isa::lookup(triple)
        .map_err(|e| Error::new(format!("target machine is not supported: {e}")))?;
    // Infer only CPU features. Keep the selected target's ABI, including
    // Windows calling conventions when compiling a PE on a Linux host.
    if native {
        if !cfg!(target_arch = "x86_64") {
            return Err(Error::new("--native requires an x86-64 build host"));
        }
        cranelift_native::infer_native_flags(&mut isa_builder)
            .map_err(|e| Error::new(format!("cannot detect host CPU features: {e}")))?;
    }
    let isa = isa_builder
        .finish(settings::Flags::new(flags))
        .map_err(|e| Error::new(format!("Cranelift target creation failed: {e}")))?;
    let builder = ObjectBuilder::new(isa, "sang_v2_program".to_owned(), default_libcall_names())
        .map_err(|e| Error::new(format!("native object setup failed: {e}")))?;
    let mut module = ObjectModule::new(builder);

    let mut ids = HashMap::new();
    cranelift_backend::declare_runtime(&mut module, &mut ids)?;
    cranelift_backend::declare_externs(&mut module, &program.externs, &mut ids, Linkage::Import)?;
    let signatures =
        cranelift_backend::declare_program(&mut module, program, &mut ids, object_symbol)?;
    let lines = cranelift_backend::compile_program(&mut module, program, &ids, &signatures)?;
    let mut product = module.finish();
    if !sources.is_empty() {
        dwarf::emit(&mut product, sources, &lines)?;
    }
    product
        .emit()
        .map_err(|e| Error::new(format!("native object emission failed: {e}")))
}

/// Runtime object embedded by `build.rs`. There is no host runtime dependency:
/// the bytes are target machine code produced when this compiler was built.
pub fn runtime_object(target: BuildTarget, print_result: bool) -> &'static [u8] {
    match (target, print_result) {
        (BuildTarget::LinuxX86_64, true) => {
            include_bytes!(concat!(env!("OUT_DIR"), "/sang-v2-runtime-linux-print.o"))
        }
        (BuildTarget::LinuxX86_64, false) => {
            include_bytes!(concat!(env!("OUT_DIR"), "/sang-v2-runtime-linux-bytes.o"))
        }
        (BuildTarget::WindowsX86_64, true) => {
            include_bytes!(concat!(env!("OUT_DIR"), "/sang-v2-runtime-windows-print.o"))
        }
        (BuildTarget::WindowsX86_64, false) => {
            include_bytes!(concat!(env!("OUT_DIR"), "/sang-v2-runtime-windows-bytes.o"))
        }
    }
}

/// Freestanding DEFLATE kernel objects (scalar and AVX2/BMI2) embedded by
/// `build.rs`, linked after the runtime object for Linux ELF. Other targets
/// get no C objects and the runtime reports an unsupported error code.
pub fn inflate_kernel_objects(target: BuildTarget) -> &'static [&'static [u8]] {
    match target {
        #[cfg(sang_inflate_aot)]
        BuildTarget::LinuxX86_64 => &[
            include_bytes!(concat!(env!("OUT_DIR"), "/sang-v2-inflate-scalar.o")),
            include_bytes!(concat!(env!("OUT_DIR"), "/sang-v2-inflate-avx2.o")),
        ],
        _ => &[],
    }
}
