use super::hir::{
    CType, HirBlock, HirExpr, HirExprKind, HirFunction, HirProgram, HirStmt, Structs, Type,
};
use super::syntax::{BinOp, UnaryOp};
use std::fmt::Write;

const CALL_STACK_BUDGET_BYTES: i64 = 2 * 1024 * 1024;

const RUNTIME: &str = r#"#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define SANG_CALL_STACK_BUDGET_BYTES (2 * 1024 * 1024)

typedef struct {
    int64_t len;
    int64_t data[];
} sang_buffer;

static int sang_argc;
static char **sang_argv;

static void sang_simple_error(const char *message) {
    fprintf(stderr, "sang runtime error: %s\n", message);
    exit(1);
}

static inline int64_t sang_read_byte(void) {
    int byte = getchar();
    if (byte == EOF && ferror(stdin)) sang_simple_error("stdin read failed");
    return byte == EOF ? -1 : byte;
}

static inline int64_t sang_write_byte(int64_t value) {
    int byte = (uint8_t)value;
    if (putchar(byte) == EOF) sang_simple_error("stdout write failed");
    return byte;
}

static void sang_runtime_error(int64_t code) {
    if (code == 1) {
        sang_simple_error("division by zero");
    } else if (code == 2) {
        sang_simple_error("integer division overflow");
    } else {
        sang_simple_error("maximum call depth exceeded");
    }
}

static inline int64_t sang_add(int64_t a, int64_t b) {
    return (int64_t)((uint64_t)a + (uint64_t)b);
}

static inline int64_t sang_sub(int64_t a, int64_t b) {
    return (int64_t)((uint64_t)a - (uint64_t)b);
}

static inline int64_t sang_mul(int64_t a, int64_t b) {
    return (int64_t)((uint64_t)a * (uint64_t)b);
}

static inline int64_t sang_neg(int64_t a) {
    return (int64_t)(0u - (uint64_t)a);
}

static inline int64_t sang_div(int64_t a, int64_t b) {
    if (b == 0) sang_runtime_error(1);
    if (a == INT64_MIN && b == -1) sang_runtime_error(2);
    return a / b;
}

static inline int64_t sang_rem(int64_t a, int64_t b) {
    if (b == 0) sang_runtime_error(1);
    if (a == INT64_MIN && b == -1) sang_runtime_error(2);
    return a % b;
}

static inline sang_buffer *sang_buffer_alloc(int64_t len, int64_t fill) {
    if (len < 0 || (uint64_t)len > (SIZE_MAX - sizeof(sang_buffer)) / sizeof(int64_t)) {
        sang_simple_error("invalid buffer size");
    }
    size_t size = sizeof(sang_buffer) + (size_t)len * sizeof(int64_t);
    sang_buffer *buffer = (sang_buffer *)calloc(1, size);
    if (!buffer) {
        sang_simple_error("buffer allocation failed");
    }
    buffer->len = len;
    if (fill != 0) {
        for (int64_t i = 0; i < len; ++i) {
            buffer->data[i] = fill;
        }
    }
    return buffer;
}

static inline int64_t sang_buffer_len(const sang_buffer *buffer) {
    return buffer->len;
}

static inline void sang_check_index(const sang_buffer *buffer, int64_t index) {
    if (index < 0 || index >= buffer->len) {
        sang_simple_error("index out of bounds");
    }
}

static inline int64_t sang_buffer_load(const sang_buffer *buffer, int64_t index) {
    sang_check_index(buffer, index);
    return buffer->data[index];
}

static inline void sang_buffer_store(sang_buffer *buffer, int64_t index, int64_t value) {
    sang_check_index(buffer, index);
    buffer->data[index] = value;
}

static inline void sang_buffer_free(sang_buffer *buffer) {
    free(buffer);
}

static void sang_missing_integer_argument(int64_t index) {
    fprintf(stderr, "sang runtime error: missing integer argument %" PRId64 "\n", index);
    exit(1);
}

static void sang_invalid_integer_argument(int64_t index) {
    fprintf(stderr, "sang runtime error: invalid integer argument %" PRId64 "\n", index);
    exit(1);
}

static int64_t sang_parse_integer(const char *text, int64_t index) {
    const unsigned char *p = (const unsigned char *)text;
    if (*p == '+' || *p == '-') ++p;
    if (!*p) sang_invalid_integer_argument(index);
    for (const unsigned char *digit = p; *digit; ++digit) {
        if (*digit < '0' || *digit > '9') {
            sang_invalid_integer_argument(index);
        }
    }
    errno = 0;
    char *end = NULL;
    intmax_t value = strtoimax(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0' || value > INT64_MAX || value < INT64_MIN) {
        sang_invalid_integer_argument(index);
    }
    return (int64_t)value;
}

static int64_t sang_arg(int64_t index) {
    if (index < 0) {
        sang_simple_error("invalid argument index");
    }
    if (index >= sang_argc - 1) {
        sang_missing_integer_argument(index);
    }
    return sang_parse_integer(sang_argv[index + 1], index);
}

"#;

fn c_type(ty: Type) -> String {
    match ty {
        Type::I64 | Type::Bool | Type::Unit => "int64_t".into(),
        Type::CStr => "const char *".into(),
        Type::Buffer => "sang_buffer *".into(),
        Type::Slice => "const sang_buffer *".into(),
        Type::Struct(id) => format!("sang_struct_{id}"),
        Type::Enum(id) => format!("sang_enum_{id}"),
    }
}

fn literal(value: i64) -> String {
    if value == i64::MIN {
        "INT64_MIN".to_owned()
    } else if value < 0 {
        format!("-INT64_C({})", value.unsigned_abs())
    } else {
        format!("INT64_C({value})")
    }
}

fn indent(out: &mut String, depth: usize) {
    for _ in 0..depth {
        out.push_str("    ");
    }
}

fn line(out: &mut String, depth: usize, text: impl AsRef<str>) {
    indent(out, depth);
    out.push_str(text.as_ref());
    out.push('\n');
}

struct Emitter<'a> {
    program: &'a HirProgram,
    temp: usize,
}

impl Emitter<'_> {
    fn fresh(&mut self, prefix: &str) -> String {
        let id = self.temp;
        self.temp += 1;
        format!("{prefix}{id}")
    }

    fn emit_expr(&mut self, expr: &HirExpr, out: &mut String, depth: usize) -> String {
        match &expr.kind {
            HirExprKind::Variant(tag, fields) => {
                let dst = self.fresh("sang_t");
                line(out, depth, format!("{} {dst} = {{0}};", c_type(expr.ty)));
                line(out, depth, format!("{dst}.tag = {tag};"));
                for (offset, field) in fields {
                    let value = self.emit_expr(field, out, depth);
                    line(
                        out,
                        depth,
                        format!("{dst}.payload.v_{tag}.f_{offset} = {value};"),
                    );
                }
                dst
            }
            HirExprKind::Match(value, arms) => {
                let base = self.emit_expr(value, out, depth);
                let dst = (expr.ty != Type::Unit).then(|| self.fresh("sang_t"));
                if let Some(dst) = &dst {
                    line(out, depth, format!("{} {dst};", c_type(expr.ty)));
                }
                line(out, depth, format!("switch ({base}.tag) {{"));
                for (i, arm) in arms.iter().enumerate() {
                    if i + 1 == arms.len() {
                        line(out, depth, "default: {");
                    } else if let Some(tag) = arm.tag {
                        line(out, depth, format!("case {tag}: {{"));
                    }
                    if let Some(tag) = arm.tag {
                        for (name, offset, ty) in &arm.bindings {
                            line(
                                out,
                                depth + 1,
                                format!(
                                    "{} v_{name} = {base}.payload.v_{tag}.f_{offset};",
                                    c_type(*ty)
                                ),
                            );
                        }
                    }
                    self.emit_block(&arm.body, out, depth + 1, dst.as_deref());
                    line(out, depth + 1, "break;");
                    line(out, depth, "}");
                }
                line(out, depth, "}");
                dst.unwrap_or_else(|| literal(0))
            }
            HirExprKind::Struct(fields) => {
                let dst = self.fresh("sang_t");
                line(out, depth, format!("{} {dst} = {{0}};", c_type(expr.ty)));
                for (offset, field) in fields {
                    let value = self.emit_expr(field, out, depth);
                    line(out, depth, format!("{dst}.f_{offset} = {value};"));
                }
                dst
            }
            HirExprKind::Field(base, offset) => {
                let base = self.emit_expr(base, out, depth);
                format!("{base}.f_{offset}")
            }
            HirExprKind::Int(value) => literal(*value),
            HirExprKind::Bool(value) => literal(i64::from(*value)),
            HirExprKind::CStr(value) => {
                // Fixed-width octal escapes preserve UTF-8 and keep source bytes
                // out of the C preprocessor. C adds the trailing NUL.
                let mut literal = String::from("\"");
                for byte in value.as_bytes() {
                    write!(literal, "\\{byte:03o}").unwrap();
                }
                literal.push('"');
                literal
            }
            HirExprKind::Var(name) => {
                let dst = self.fresh("sang_t");
                line(out, depth, format!("{} {dst} = v_{name};", c_type(expr.ty)));
                dst
            }
            HirExprKind::Unary(op, value) => {
                let value = self.emit_expr(value, out, depth);
                let dst = self.fresh("sang_t");
                let operation = match op {
                    UnaryOp::Neg => format!("sang_neg({value})"),
                };
                line(out, depth, format!("int64_t {dst} = {operation};"));
                dst
            }
            HirExprKind::Binary(op, left, right) => {
                let left = self.emit_expr(left, out, depth);
                let right = self.emit_expr(right, out, depth);
                let operation = match op {
                    BinOp::Add => format!("sang_add({left}, {right})"),
                    BinOp::Sub => format!("sang_sub({left}, {right})"),
                    BinOp::Mul => format!("sang_mul({left}, {right})"),
                    BinOp::Div => format!("sang_div({left}, {right})"),
                    BinOp::Rem => format!("sang_rem({left}, {right})"),
                    BinOp::Eq => format!("({left} == {right})"),
                    BinOp::Ne => format!("({left} != {right})"),
                    BinOp::Lt => format!("({left} < {right})"),
                    BinOp::Le => format!("({left} <= {right})"),
                    BinOp::Gt => format!("({left} > {right})"),
                    BinOp::Ge => format!("({left} >= {right})"),
                };
                let dst = self.fresh("sang_t");
                line(out, depth, format!("int64_t {dst} = {operation};"));
                dst
            }
            HirExprKind::Call(function, args) => {
                let mut values = Vec::new();
                for arg in args {
                    values.push(self.emit_expr(arg, out, depth));
                }
                let prefix = if self.program.externs.contains_key(function) {
                    "sang_ext_"
                } else {
                    values.push("sang_fuel".to_owned());
                    "sang_fn_"
                };
                let dst = self.fresh("sang_t");
                line(
                    out,
                    depth,
                    format!(
                        "{} {dst} = {prefix}{function}({});",
                        c_type(expr.ty),
                        values.join(", ")
                    ),
                );
                dst
            }
            HirExprKind::If(condition, then_block, else_block) => {
                let condition = self.emit_expr(condition, out, depth);
                if expr.ty == Type::Unit {
                    line(out, depth, format!("if ({condition})"));
                    self.emit_block(then_block, out, depth, None);
                    line(out, depth, "else");
                    self.emit_block(else_block, out, depth, None);
                    return literal(0);
                }
                let dst = self.fresh("sang_t");
                line(out, depth, format!("{} {dst};", c_type(expr.ty)));
                line(out, depth, format!("if ({condition})"));
                self.emit_block(then_block, out, depth, Some(&dst));
                line(out, depth, "else");
                self.emit_block(else_block, out, depth, Some(&dst));
                dst
            }
            HirExprKind::Index(base, index) => {
                let base = self.emit_expr(base, out, depth);
                let index = self.emit_expr(index, out, depth);
                let dst = self.fresh("sang_t");
                line(
                    out,
                    depth,
                    format!("int64_t {dst} = sang_buffer_load({base}, {index});"),
                );
                dst
            }
            HirExprKind::Len(base) => {
                let base = self.emit_expr(base, out, depth);
                let dst = self.fresh("sang_t");
                line(
                    out,
                    depth,
                    format!("int64_t {dst} = sang_buffer_len({base});"),
                );
                dst
            }
            HirExprKind::Buffer(len, fill) => {
                let len = self.emit_expr(len, out, depth);
                let fill = self.emit_expr(fill, out, depth);
                let dst = self.fresh("sang_t");
                line(
                    out,
                    depth,
                    format!("sang_buffer *{dst} = sang_buffer_alloc({len}, {fill});"),
                );
                dst
            }
            HirExprKind::ReadByte => {
                let dst = self.fresh("sang_t");
                line(out, depth, format!("int64_t {dst} = sang_read_byte();"));
                dst
            }
            HirExprKind::WriteByte(value) => {
                let value = self.emit_expr(value, out, depth);
                let dst = self.fresh("sang_t");
                line(
                    out,
                    depth,
                    format!("int64_t {dst} = sang_write_byte({value});"),
                );
                dst
            }
            HirExprKind::Arg(index) => {
                let index = self.emit_expr(index, out, depth);
                let dst = self.fresh("sang_t");
                line(out, depth, format!("int64_t {dst} = sang_arg({index});"));
                dst
            }
        }
    }

    fn emit_block(
        &mut self,
        block: &HirBlock,
        out: &mut String,
        depth: usize,
        capture: Option<&str>,
    ) {
        line(out, depth, "{");
        for statement in &block.statements {
            self.emit_stmt(statement, out, depth + 1);
        }
        if let Some(tail) = &block.tail {
            let value = self.emit_expr(tail, out, depth + 1);
            if let Some(capture) = capture {
                line(out, depth + 1, format!("{capture} = {value};"));
            }
        }
        for statement in block.statements.iter().rev() {
            if let HirStmt::Let(binding) = statement {
                if binding.value.ty == Type::Buffer {
                    line(
                        out,
                        depth + 1,
                        format!("sang_buffer_free(v_{});", binding.name),
                    );
                }
            }
        }
        line(out, depth, "}");
    }

    fn emit_stmt(&mut self, statement: &HirStmt, out: &mut String, depth: usize) {
        match statement {
            HirStmt::Let(binding) => {
                let value = self.emit_expr(&binding.value, out, depth);
                line(
                    out,
                    depth,
                    format!("{} v_{} = {value};", c_type(binding.value.ty), binding.name),
                );
            }
            HirStmt::Assign(assign) => {
                let value = self.emit_expr(&assign.value, out, depth);
                let mut target = format!("v_{}", assign.name);
                for offset in &assign.offsets {
                    write!(target, ".f_{offset}").unwrap();
                }
                line(out, depth, format!("{target} = {value};"));
            }
            HirStmt::IndexAssign(assign) => {
                let buffer = self.fresh("sang_t");
                line(
                    out,
                    depth,
                    format!("sang_buffer *{buffer} = v_{};", assign.name),
                );
                let index = self.emit_expr(&assign.index, out, depth);
                let value = self.emit_expr(&assign.value, out, depth);
                line(
                    out,
                    depth,
                    format!("sang_buffer_store({buffer}, {index}, {value});"),
                );
            }
            HirStmt::Eval(value) => {
                self.emit_expr(value, out, depth);
            }
            HirStmt::While(condition, body) => {
                line(out, depth, "for (;;) {");
                let condition = self.emit_expr(condition, out, depth + 1);
                line(out, depth + 1, format!("if (!{condition}) break;"));
                self.emit_block(body, out, depth + 1, None);
                line(out, depth, "}");
            }
            HirStmt::For(loop_stmt) => {
                let start = self.emit_expr(&loop_stmt.start, out, depth);
                let start_value = self.fresh("sang_start");
                line(out, depth, format!("int64_t {start_value} = {start};"));
                let end = self.emit_expr(&loop_stmt.end, out, depth);
                let end_value = self.fresh("sang_end");
                line(out, depth, format!("int64_t {end_value} = {end};"));
                line(
                    out,
                    depth,
                    format!(
                        "for (int64_t v_{} = {start_value}; v_{} < {end_value}; ++v_{})",
                        loop_stmt.name, loop_stmt.name, loop_stmt.name
                    ),
                );
                self.emit_block(&loop_stmt.body, out, depth, None);
            }
        }
    }
}

fn expr_cost(structs: &Structs, expr: &HirExpr) -> usize {
    structs.words(expr.ty)
        + match &expr.kind {
            HirExprKind::Match(value, arms) => {
                expr_cost(structs, value)
                    + arms
                        .iter()
                        .map(|arm| {
                            block_cost(structs, &arm.body)
                                + arm
                                    .bindings
                                    .iter()
                                    .map(|(_, _, ty)| structs.words(*ty))
                                    .sum::<usize>()
                        })
                        .sum::<usize>()
            }
            HirExprKind::Struct(fields) | HirExprKind::Variant(_, fields) => {
                fields.iter().map(|(_, e)| expr_cost(structs, e)).sum()
            }
            HirExprKind::Field(base, _) => expr_cost(structs, base),
            HirExprKind::ReadByte
            | HirExprKind::Int(_)
            | HirExprKind::Bool(_)
            | HirExprKind::CStr(_)
            | HirExprKind::Var(_) => 0,
            HirExprKind::Unary(_, value)
            | HirExprKind::Len(value)
            | HirExprKind::Arg(value)
            | HirExprKind::WriteByte(value) => expr_cost(structs, value),
            HirExprKind::Binary(_, left, right)
            | HirExprKind::Index(left, right)
            | HirExprKind::Buffer(left, right) => {
                expr_cost(structs, left) + expr_cost(structs, right)
            }
            HirExprKind::Call(_, args) => args
                .iter()
                .map(|arg| expr_cost(structs, arg) + structs.words(arg.ty) - 1)
                .sum(),
            HirExprKind::If(condition, then_block, else_block) => {
                expr_cost(structs, condition)
                    + block_cost(structs, then_block)
                    + block_cost(structs, else_block)
            }
        }
}

fn block_cost(structs: &Structs, block: &HirBlock) -> usize {
    block
        .statements
        .iter()
        .map(|statement| match statement {
            HirStmt::Let(binding) => {
                expr_cost(structs, &binding.value) + structs.words(binding.value.ty) - 1
            }
            HirStmt::Assign(assign) => expr_cost(structs, &assign.value),
            HirStmt::IndexAssign(assign) => {
                expr_cost(structs, &assign.index) + expr_cost(structs, &assign.value)
            }
            HirStmt::For(loop_stmt) => {
                expr_cost(structs, &loop_stmt.start)
                    + expr_cost(structs, &loop_stmt.end)
                    + block_cost(structs, &loop_stmt.body)
            }
            HirStmt::While(condition, body) => {
                expr_cost(structs, condition) + block_cost(structs, body)
            }
            HirStmt::Eval(value) => expr_cost(structs, value),
        })
        .sum::<usize>()
        + block
            .tail
            .as_ref()
            .map(|expr| expr_cost(structs, expr))
            .unwrap_or(0)
}

fn max_call_args(expr: &HirExpr) -> usize {
    let nested = match &expr.kind {
        HirExprKind::Match(value, arms) => arms
            .iter()
            .map(|arm| block_max_call_args(&arm.body))
            .fold(max_call_args(value), usize::max),
        HirExprKind::Struct(fields) | HirExprKind::Variant(_, fields) => fields
            .iter()
            .map(|(_, e)| max_call_args(e))
            .max()
            .unwrap_or(0),
        HirExprKind::Field(base, _) => max_call_args(base),
        HirExprKind::ReadByte
        | HirExprKind::Int(_)
        | HirExprKind::Bool(_)
        | HirExprKind::CStr(_)
        | HirExprKind::Var(_) => 0,
        HirExprKind::Unary(_, value)
        | HirExprKind::Len(value)
        | HirExprKind::Arg(value)
        | HirExprKind::WriteByte(value) => max_call_args(value),
        HirExprKind::Binary(_, left, right)
        | HirExprKind::Index(left, right)
        | HirExprKind::Buffer(left, right) => max_call_args(left).max(max_call_args(right)),
        HirExprKind::Call(_, args) => args
            .iter()
            .map(max_call_args)
            .max()
            .unwrap_or(0)
            .max(args.len() + 1),
        HirExprKind::If(condition, then_block, else_block) => max_call_args(condition)
            .max(block_max_call_args(then_block))
            .max(block_max_call_args(else_block)),
    };
    nested
}

fn block_max_call_args(block: &HirBlock) -> usize {
    block
        .statements
        .iter()
        .map(|statement| match statement {
            HirStmt::Let(binding) => max_call_args(&binding.value),
            HirStmt::Assign(assign) => max_call_args(&assign.value),
            HirStmt::IndexAssign(assign) => {
                max_call_args(&assign.index).max(max_call_args(&assign.value))
            }
            HirStmt::For(loop_stmt) => max_call_args(&loop_stmt.start)
                .max(max_call_args(&loop_stmt.end))
                .max(block_max_call_args(&loop_stmt.body)),
            HirStmt::While(condition, body) => {
                max_call_args(condition).max(block_max_call_args(body))
            }
            HirStmt::Eval(value) => max_call_args(value),
        })
        .max()
        .unwrap_or(0)
        .max(block.tail.as_ref().map(max_call_args).unwrap_or(0))
}

fn frame_cost(function: &HirFunction, structs: &Structs) -> i64 {
    let slots = block_cost(structs, &function.body)
        .saturating_add(block_max_call_args(&function.body))
        .saturating_add(structs.words(function.return_type));
    256i64.saturating_add(
        i64::try_from(slots)
            .unwrap_or(i64::MAX / 8)
            .saturating_mul(8),
    )
}

fn prototype(function: &HirFunction) -> String {
    let mut params = function
        .params
        .iter()
        .map(|(name, ty)| format!("{} v_{name}", c_type(*ty)))
        .collect::<Vec<_>>();
    params.push("int64_t sang_fuel".to_owned());
    format!(
        "static inline {} sang_fn_{}({})",
        c_type(function.return_type),
        function.name,
        params.join(", ")
    )
}

/// Generate a complete optimized-C translation unit from typed HIR. The C
/// compiler is invoked by the CLI; this function itself has no process or
/// shell interaction.
pub fn generate_c(program: &HirProgram) -> String {
    let mut out = RUNTIME.to_owned();
    if !program.externs.is_empty() {
        // Use a private C identifier so system headers, macros and C keywords
        // cannot change an extern declaration. Keep the platform symbol prefix.
        out.push_str("#define SANG_STR_(x) #x\n#define SANG_STR(x) SANG_STR_(x)\n");
        let abi_type = |ty: CType| match ty {
            CType::I32 => "int32_t",
            CType::I64 => "int64_t",
            CType::CStr => "const char *",
        };
        for (name, external) in &program.externs {
            let mut params = external
                .params
                .iter()
                .copied()
                .map(abi_type)
                .collect::<Vec<_>>();
            if params.is_empty() {
                params.push("void");
            }
            writeln!(out, "extern {} sang_ext_{name}({}) __asm__(SANG_STR(__USER_LABEL_PREFIX__) \"{name}\");", abi_type(external.result), params.join(", ")).unwrap();
        }
    }
    for (id, layout) in program.structs.layouts.iter().enumerate() {
        writeln!(out, "typedef struct {{").unwrap();
        if !layout.variants.is_empty() {
            writeln!(out, "    int64_t tag;").unwrap();
            if layout.words > 1 {
                writeln!(out, "    union {{").unwrap();
                for (tag, variant) in layout.variants.iter().enumerate() {
                    if variant.payload.is_empty() {
                        continue;
                    }
                    writeln!(out, "        struct {{").unwrap();
                    for (offset, ty) in &variant.payload {
                        writeln!(out, "            {} f_{offset};", c_type(*ty)).unwrap();
                    }
                    writeln!(out, "        }} v_{tag};").unwrap();
                }
                writeln!(out, "    }} payload;").unwrap();
            }
            writeln!(out, "}} sang_enum_{id};").unwrap();
            continue;
        }
        if layout.fields.is_empty() {
            writeln!(out, "    int64_t empty;").unwrap();
        }
        for field in &layout.fields {
            writeln!(out, "    {} f_{};", c_type(field.ty), field.offset).unwrap();
        }
        writeln!(out, "}} sang_struct_{id};").unwrap();
    }
    for function in &program.functions {
        writeln!(out, "{};", prototype(function)).unwrap();
    }
    out.push('\n');
    for function in &program.functions {
        writeln!(out, "{} {{", prototype(function)).unwrap();
        let cost = frame_cost(function, &program.structs);
        writeln!(
            out,
            "    if (sang_fuel < INT64_C({cost})) sang_runtime_error(3);"
        )
        .unwrap();
        writeln!(out, "    sang_fuel = sang_sub(sang_fuel, INT64_C({cost}));").unwrap();
        writeln!(out, "    {} sang_result;", c_type(function.return_type)).unwrap();
        let mut emitter = Emitter { program, temp: 0 };
        emitter.emit_block(&function.body, &mut out, 0, Some("sang_result"));
        writeln!(out, "    return sang_result;").unwrap();
        writeln!(out, "}}\n").unwrap();
    }
    out.push_str(
        r#"int main(int argc, char **argv) {
    sang_argc = argc;
    sang_argv = argv;
    int64_t result = sang_fn_main(SANG_CALL_STACK_BUDGET_BYTES);
"#,
    );
    if program.writes_bytes {
        out.push_str(
            "    if (fflush(stdout) == EOF) sang_simple_error(\"stdout write failed\");\n",
        );
    } else {
        out.push_str(
            r#"    printf("%" PRId64 "\n", result);
"#,
        );
    }
    out.push_str("    return 0;\n}\n");
    let _ = CALL_STACK_BUDGET_BYTES;
    out
}
