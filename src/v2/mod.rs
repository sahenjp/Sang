//! `import "math.sg"` loads a file relative to the importing file. All declarations
//! are public and shared across the program, including transitive imports. Each
//! file is loaded once. Distinct declarations must have unique names within
//! their namespace (types or functions, including externs).
//!
//! A declaration such as `extern "C" fn labs(x i64) i64` calls a native symbol
//! with no Sang runtime arguments. Only run trusted programs. The declaration
//! must match the native ABI and callers must meet the C function's preconditions.
//!
//! Extern integers use signed i64 or i32. Sang narrows i32 arguments and sign
//! extends i32 results. A `cstr` parameter borrows a read-only, NUL-terminated
//! byte string for the call. UTF-8 literals are single-line. Only e"..." literals
//! process escapes. C functions must not modify or retain the pointer.

pub mod aot_native;
pub mod cli;
mod cranelift_backend;
pub mod edit;
pub mod error;
pub mod format;
pub mod gpu_cuda;
pub mod hir;
pub mod jit;
pub mod json;
pub mod linker;
pub mod mir;
mod modules;
pub mod syntax;
pub mod token;
pub mod verify;
