//! Direct native AOT backend: MIR is lowered to Cranelift IR by the shared
//! `cranelift_backend` lowering and emitted as an ELF object file. `cc` only
//! links that object against the fixed runtime shim in `runtime_native.c`;
//! no part of the Sang program is turned into C.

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

/// The C `main` in the runtime shim calls this symbol.
const ENTRY_SYMBOL: &str = "sang_v2_main";

/// Fixed runtime helpers, compiled beside the object at link time.
pub const RUNTIME_SOURCE: &str = include_str!("runtime_native.c");

/// Selects whether the runtime prints `main`'s integer result.
pub const PRINT_RESULT_DEFINE: &str = "SANG_PRINT_RESULT";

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
    compile_with_sources(program, &[])
}

pub(super) fn compile_with_sources(
    program: &MirProgram,
    sources: &[super::modules::DebugSource],
) -> Result<Vec<u8>> {
    let mut flags = settings::builder();
    for (name, value) in [
        ("use_colocated_libcalls", "false"),
        // The object is linked into a position independent executable by
        // default, so every reference must be PIC.
        ("is_pic", "true"),
        (
            "opt_level",
            if sources.is_empty() { "speed" } else { "none" },
        ),
    ] {
        flags
            .set(name, value)
            .map_err(|e| Error::new(format!("Cranelift setting failed: {e}")))?;
    }
    let isa_builder = cranelift_native::builder()
        .map_err(|e| Error::new(format!("host machine is not supported: {e}")))?;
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
