//! A declaration such as `extern "C" fn labs(x i64) i64` calls a native symbol
//! with no Sang runtime arguments. Only run trusted programs. The declaration
//! must match the native ABI and callers must meet the C function's preconditions.
//!
//! Extern integers use signed i64 or i32. Sang narrows i32 arguments and sign
//! extends i32 results. A `cstr` parameter borrows a read-only, NUL-terminated
//! UTF-8 string for the call. Quoted strings are single-line, with no escape
//! processing. C functions must not modify or retain the pointer.

pub mod aot;
pub mod cli;
pub mod edit;
pub mod error;
pub mod format;
pub mod hir;
pub mod jit;
pub mod mir;
pub mod syntax;
pub mod token;
