use super::error::{Error, Result};
use super::hir::{
    EffectInfo, ExternSignature, HirBlock, HirExpr, HirExprKind, HirFor, HirFunction, HirHandle,
    HirIndexAssign, HirLet, HirProgram, HirStmt, Signature, Structs, Type, FRAME_PARAM,
    FRAME_TAG_WORD, FRAME_VALUE_WORD,
};
use super::syntax::{BinOp, Elem, UnaryOp};
use std::collections::{BTreeMap, HashMap};

mod affine;
pub(super) mod cfg;
mod fusion;
pub(super) mod loops;
mod opt;
mod ownership;
mod parallel;

pub type BlockId = usize;
pub type ValueId = usize;
pub type LocalId = usize;

#[derive(Clone, Debug)]
pub struct MirProgram {
    pub structs: Structs,
    /// Declared effects, with the dispatch symbol of every operation.
    pub effects: Vec<EffectInfo>,
    /// Symbols called before optimization, including calls in folded branches.
    pub externs: BTreeMap<String, ExternSignature>,
    pub functions: Vec<MirFunction>,
}

#[derive(Clone, Debug)]
pub struct MirFunction {
    pub(crate) debug: Option<DebugLocations>,
    pub name: String,
    pub params: Vec<Type>,
    pub return_type: Type,
    pub values: Vec<Type>,
    pub locals: Vec<Type>,
    pub blocks: Vec<MirBlock>,
}

#[derive(Clone, Debug)]
pub struct MirBlock {
    pub params: Vec<ValueId>,
    pub instructions: Vec<MirInst>,
    pub terminator: Option<Terminator>,
}

#[derive(Clone, Debug)]
pub enum MirInst {
    Variant {
        dst: ValueId,
        tag: usize,
        fields: Vec<(usize, ValueId)>,
    },
    Tag {
        dst: ValueId,
        base: ValueId,
    },
    Payload {
        dst: ValueId,
        base: ValueId,
        tag: usize,
        offset: usize,
    },
    Struct {
        dst: ValueId,
        fields: Vec<(usize, ValueId)>,
    },
    FieldGet {
        dst: ValueId,
        base: ValueId,
        offset: usize,
    },
    FieldSet {
        local: LocalId,
        offsets: Vec<usize>,
        value: ValueId,
    },
    CStr {
        dst: ValueId,
        value: std::ffi::CString,
    },
    Const {
        dst: ValueId,
        value: i64,
    },
    FloatConst {
        dst: ValueId,
        value: f64,
    },
    Unary {
        dst: ValueId,
        op: UnaryOp,
        value: ValueId,
    },
    Binary {
        dst: ValueId,
        op: BinOp,
        left: ValueId,
        right: ValueId,
    },
    FuncAddr {
        dst: ValueId,
        function: String,
    },
    CallIndirect {
        dst: ValueId,
        callee: ValueId,
        args: Vec<ValueId>,
    },
    Call {
        dst: ValueId,
        function: String,
        args: Vec<ValueId>,
    },
    LocalGet {
        dst: ValueId,
        local: LocalId,
    },
    LocalSet {
        local: LocalId,
        value: ValueId,
    },
    BytesOf { dst: ValueId, string: ValueId },
    Subslice { dst: ValueId, buffer: ValueId, start: ValueId, end: ValueId },
    BufferAlloc {
        dst: ValueId,
        len: ValueId,
        fill: ValueId,
    },
    BufferLen {
        dst: ValueId,
        buffer: ValueId,
    },
    BufferLoad {
        dst: ValueId,
        buffer: ValueId,
        index: ValueId,
    },
    BufferStore {
        buffer: ValueId,
        index: ValueId,
        value: ValueId,
    },
    BufferFree {
        buffer: ValueId,
    },
    ReadByte {
        dst: ValueId,
    },
    WriteByte {
        dst: ValueId,
        byte: ValueId,
    },
    Arg {
        dst: ValueId,
        index: ValueId,
    },
    /// The innermost handler frame for `effect`, or zero when the effect is
    /// unhandled. The compiler rejects unhandled effects, so zero is a guard.
    EffectFind {
        dst: ValueId,
        effect: usize,
    },
    /// The frame a handler abort is unwinding to, or zero.
    EffectPending {
        dst: ValueId,
    },
    /// Records that `frame` is aborting with `value`.
    EffectAbort {
        frame: ValueId,
        value: ValueId,
    },
    /// Clears the abort state and yields the value the handler produced.
    EffectTake {
        dst: ValueId,
    },
    /// Calls the dispatch function of one operation with the frame the
    /// `perform` reached.
    EffectDispatch {
        frame: ValueId,
        dispatch: String,
        args: Vec<ValueId>,
    },
    /// Allocates this `handle`'s frame on the stack, links it into the global
    /// handler stack and stores the captured values.
    HandlerEnter {
        dst: ValueId,
        effect: usize,
        site: usize,
        captures: Vec<ValueId>,
        /// Where this handle's body unwinds to when a handler aborts.
        unwind: BlockId,
    },
    /// Unlinks a handler frame.
    HandlerExit {
        frame: ValueId,
    },
    FrameLoad {
        dst: ValueId,
        frame: ValueId,
        offset: usize,
    },
    FrameStore {
        frame: ValueId,
        offset: usize,
        value: ValueId,
    },
}

impl MirInst {
    pub(super) fn destination(&self) -> Option<ValueId> {
        match self {
            MirInst::Struct { dst, .. }
            | MirInst::Variant { dst, .. }
            | MirInst::Tag { dst, .. }
            | MirInst::Payload { dst, .. }
            | MirInst::FieldGet { dst, .. }
            | MirInst::Const { dst, .. }
            | MirInst::FloatConst { dst, .. }
            | MirInst::CStr { dst, .. }
            | MirInst::Unary { dst, .. }
            | MirInst::Binary { dst, .. }
            | MirInst::FuncAddr { dst, .. }
            | MirInst::CallIndirect { dst, .. }
            | MirInst::Call { dst, .. }
            | MirInst::LocalGet { dst, .. }
            | MirInst::BytesOf { dst, .. }
            | MirInst::Subslice { dst, .. }
            | MirInst::BufferAlloc { dst, .. }
            | MirInst::BufferLen { dst, .. }
            | MirInst::BufferLoad { dst, .. }
            | MirInst::ReadByte { dst }
            | MirInst::WriteByte { dst, .. }
            | MirInst::Arg { dst, .. }
            | MirInst::EffectFind { dst, .. }
            | MirInst::EffectPending { dst }
            | MirInst::EffectTake { dst }
            | MirInst::HandlerEnter { dst, .. }
            | MirInst::FrameLoad { dst, .. } => Some(*dst),
            MirInst::FieldSet { .. }
            | MirInst::LocalSet { .. }
            | MirInst::BufferStore { .. }
            | MirInst::BufferFree { .. }
            | MirInst::EffectAbort { .. }
            | MirInst::EffectDispatch { .. }
            | MirInst::HandlerExit { .. }
            | MirInst::FrameStore { .. } => None,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Terminator {
    Jump {
        target: BlockId,
        args: Vec<ValueId>,
    },
    Branch {
        condition: ValueId,
        then_target: BlockId,
        then_args: Vec<ValueId>,
        else_target: BlockId,
        else_args: Vec<ValueId>,
    },
    Return {
        value: ValueId,
    },
    RuntimeError {
        code: i64,
    },
    /// Leave the function immediately because a handler further up the call
    /// stack is aborting. The runtime abort state carries the payload.
    Propagate,
}

impl Terminator {
    pub(super) fn edges(&self) -> impl Iterator<Item = (BlockId, &[ValueId])> {
        let successors = match self {
            Terminator::Jump { target, args } => [Some((*target, args.as_slice())), None],
            Terminator::Branch {
                then_target,
                then_args,
                else_target,
                else_args,
                ..
            } => [
                Some((*then_target, then_args.as_slice())),
                Some((*else_target, else_args.as_slice())),
            ],
            Terminator::Return { .. } | Terminator::RuntimeError { .. } | Terminator::Propagate => {
                [None, None]
            }
        };
        successors.into_iter().flatten()
    }

    pub(super) fn successors(&self) -> impl Iterator<Item = BlockId> + '_ {
        self.edges().map(|(target, _)| target)
    }
}

#[derive(Clone, Copy)]
enum VarLoc {
    Ssa(ValueId),
    Local(LocalId),
}

/// Source of a user-visible variable's value in MIR for debug metadata.
#[derive(Clone, Debug)]
pub(crate) enum DebugVarSource {
    Ssa(ValueId),
    Local(LocalId),
}

/// User-visible parameter or local variable recorded during debug lowering.
#[derive(Clone, Debug)]
pub(crate) struct DebugVariable {
    pub name: String,
    pub ty: Type,
    pub is_param: bool,
    pub source: DebugVarSource,
    pub decl_source: u32,
}

/// Byte offsets in the combined module source space, indexed like the MIR.
#[derive(Clone, Debug, Default)]
pub(crate) struct DebugLocations {
    pub entry: u32,
    pub instructions: Vec<Vec<u32>>,
    pub terminators: Vec<u32>,
    pub variables: Vec<DebugVariable>,
}

#[derive(Clone, Copy)]
struct LoopScope {
    exit: BlockId,
    continue_target: Option<BlockId>,
    scope_depth: usize,
}

struct Builder<'a> {
    debug: Option<DebugLocations>,
    location: u32,
    values: Vec<Type>,
    locals: Vec<Type>,
    blocks: Vec<MirBlock>,
    /// Lexically live buffer frees and handler exits, in acquisition order.
    cleanups: Vec<MirInst>,
    loops: Vec<LoopScope>,
    /// Where an aborting call or `perform` jumps: the innermost enclosing
    /// `handle` unwind block, then the function's propagate epilogue.
    propagate: Vec<BlockId>,
    /// Functions whose return may carry a handler abort.
    abortable: &'a std::collections::HashSet<String>,
    /// Declared effects, for the dispatch symbol of each operation.
    effects: &'a [EffectInfo],
    string_regions: bool,
}

impl Builder<'_> {
    fn new<'a>(
        abortable: &'a std::collections::HashSet<String>,
        effects: &'a [EffectInfo],
    ) -> Builder<'a> {
        Builder {
            debug: None,
            location: 0,
            values: Vec::new(),
            locals: Vec::new(),
            blocks: Vec::new(),
            cleanups: Vec::new(),
            loops: Vec::new(),
            propagate: Vec::new(),
            abortable,
            effects,
            string_regions: false,
        }
    }

    fn propagate_target(&self) -> Result<BlockId> {
        self.propagate
            .last()
            .copied()
            .ok_or_else(|| Error::new("internal missing abort target"))
    }

    /// Branch on the runtime abort state so an aborting call unwinds to the
    /// innermost handler. Pure code pays nothing.
    fn check_abort(&mut self, end: BlockId) -> Result<BlockId> {
        let pending = self.value(Type::I64);
        self.inst(end, MirInst::EffectPending { dst: pending });
        let zero = self.const_int(end, 0);
        let raised = self.binary_inst(end, Type::Bool, BinOp::Ne, pending, zero);
        let target = self.propagate_target()?;
        let resumed = self.block();
        self.terminate(
            end,
            Terminator::Branch {
                condition: raised,
                then_target: target,
                then_args: Vec::new(),
                else_target: resumed,
                else_args: Vec::new(),
            },
        )?;
        Ok(resumed)
    }

    fn value(&mut self, ty: Type) -> ValueId {
        self.values.push(ty);
        self.values.len() - 1
    }

    fn local(&mut self, ty: Type) -> LocalId {
        self.locals.push(ty);
        self.locals.len() - 1
    }

    fn record_debug_var(
        &mut self,
        name: &str,
        ty: Type,
        is_param: bool,
        source: DebugVarSource,
        decl_source: u32,
    ) {
        if name.starts_with('$') {
            return;
        }
        if let Some(debug) = &mut self.debug {
            debug.variables.push(DebugVariable {
                name: name.to_owned(),
                ty,
                is_param,
                source,
                decl_source,
            });
        }
    }

    fn block(&mut self) -> BlockId {
        if let Some(debug) = &mut self.debug {
            debug.instructions.push(Vec::new());
            debug.terminators.push(self.location);
        }
        self.blocks.push(MirBlock {
            params: Vec::new(),
            instructions: Vec::new(),
            terminator: None,
        });
        self.blocks.len() - 1
    }

    fn inst(&mut self, block: BlockId, inst: MirInst) {
        if let Some(debug) = &mut self.debug {
            debug.instructions[block].push(self.location);
        }
        if let Some(block) = self.blocks.get_mut(block) {
            block.instructions.push(inst);
        }
    }

    fn terminate(&mut self, block: BlockId, terminator: Terminator) -> Result<()> {
        if let Some(debug) = &mut self.debug {
            debug.terminators[block] = self.location;
        }
        let block = self
            .blocks
            .get_mut(block)
            .ok_or_else(|| Error::new("internal invalid MIR block"))?;
        if block.terminator.is_some() {
            return Err(Error::new("internal duplicate MIR terminator"));
        }
        block.terminator = Some(terminator);
        Ok(())
    }

    fn const_int(&mut self, block: BlockId, value: i64) -> ValueId {
        self.const_typed(block, Type::I64, value)
    }

    fn const_typed(&mut self, block: BlockId, ty: Type, value: i64) -> ValueId {
        let dst = self.value(ty);
        self.inst(block, MirInst::Const { dst, value });
        dst
    }

    fn binary_inst(
        &mut self,
        block: BlockId,
        ty: Type,
        op: BinOp,
        left: ValueId,
        right: ValueId,
    ) -> ValueId {
        let dst = self.value(ty);
        self.inst(
            block,
            MirInst::Binary {
                dst,
                op,
                left,
                right,
            },
        );
        dst
    }

    fn local_get(&mut self, block: BlockId, local: LocalId, ty: Type) -> ValueId {
        let dst = self.value(ty);
        self.inst(block, MirInst::LocalGet { dst, local });
        dst
    }

    /// Lower signed division/remainder with explicit zero and overflow traps.
    /// The merge block parameter carries the successful result, keeping the
    /// operation inside the same SSA CFG discipline as expression-level `if`.
    fn checked_division(
        &mut self,
        op: BinOp,
        result_type: Type,
        left: ValueId,
        right: ValueId,
        end: BlockId,
    ) -> Result<(ValueId, BlockId)> {
        // A literal other than 0 and -1 rules out both error paths. Avoid
        // splitting a straight-line body before the inliner sees it.
        if matches!(
            self.blocks[end].instructions.last(),
            Some(MirInst::Const { dst, value }) if *dst == right && !matches!(*value, 0 | -1)
        ) {
            return Ok((self.binary_inst(end, result_type, op, left, right), end));
        }
        let zero = self.const_int(end, 0);
        let right_zero = self.binary_inst(end, Type::Bool, BinOp::Eq, right, zero);
        let check_overflow = self.block();
        let error_zero = self.block();
        self.terminate(
            end,
            Terminator::Branch {
                condition: right_zero,
                then_target: error_zero,
                then_args: Vec::new(),
                else_target: check_overflow,
                else_args: Vec::new(),
            },
        )?;

        let min = self.const_int(check_overflow, i64::MIN);
        let left_min = self.binary_inst(check_overflow, Type::Bool, BinOp::Eq, left, min);
        let check_minus_one = self.block();
        let error_overflow = self.block();
        let ok = self.block();
        self.terminate(
            check_overflow,
            Terminator::Branch {
                condition: left_min,
                then_target: check_minus_one,
                then_args: Vec::new(),
                else_target: ok,
                else_args: Vec::new(),
            },
        )?;

        let minus_one = self.const_int(check_minus_one, -1);
        let right_minus_one =
            self.binary_inst(check_minus_one, Type::Bool, BinOp::Eq, right, minus_one);
        self.terminate(
            check_minus_one,
            Terminator::Branch {
                condition: right_minus_one,
                then_target: error_overflow,
                then_args: Vec::new(),
                else_target: ok,
                else_args: Vec::new(),
            },
        )?;

        self.terminate(error_zero, Terminator::RuntimeError { code: 1 })?;
        self.terminate(error_overflow, Terminator::RuntimeError { code: 2 })?;

        let divided = self.binary_inst(ok, result_type, op, left, right);
        let merge = self.block();
        self.terminate(
            ok,
            Terminator::Jump {
                target: merge,
                args: vec![divided],
            },
        )?;
        let result = self.value(result_type);
        if let Some(block) = self.blocks.get_mut(merge) {
            block.params.push(result);
        }
        Ok((result, merge))
    }

    // An early return must leave the success continuation's stack intact.
    fn emit_cleanups(&mut self, block: BlockId, start: usize) {
        for index in (start..self.cleanups.len()).rev() {
            self.inst(block, self.cleanups[index].clone());
        }
    }

    fn lower_block(
        &mut self,
        block: &HirBlock,
        mut current: BlockId,
        env: &mut HashMap<String, VarLoc>,
    ) -> Result<(Option<ValueId>, BlockId)> {
        let mut introduced = Vec::new();
        let scope = self.cleanups.len();
        let outer = self.location;
        for statement in &block.statements {
            self.location = match statement {
                HirStmt::Let(s) => s.span.start,
                HirStmt::Assign(s) => s.span.start,
                HirStmt::IndexAssign(s) => s.span.start,
                HirStmt::For(s) => s.span.start,
                HirStmt::Break(span) | HirStmt::Continue(span) => span.start,
                HirStmt::While(e, _) | HirStmt::Eval(e) | HirStmt::FrameStore { value: e, .. } => {
                    e.span.start
                }
            } as u32;
            current = self.lower_stmt(statement, current, env, &mut introduced)?;
        }
        let (tail, end) = match &block.tail {
            Some(tail) => {
                self.location = tail.span.start as u32;
                let (value, end) = self.lower_expr(tail, current, env)?;
                (Some(value), end)
            }
            None => (None, current),
        };
        if self.blocks[end].terminator.is_none() {
            self.emit_cleanups(end, scope);
        }
        self.cleanups.truncate(scope);
        for name in introduced {
            env.remove(&name);
        }
        self.location = outer;
        Ok((tail, end))
    }

    fn lower_arm(
        &mut self,
        body: &HirBlock,
        target: BlockId,
        env: &mut HashMap<String, VarLoc>,
        merge: BlockId,
        ty: Type,
    ) -> Result<()> {
        let (tail, end) = self.lower_block(body, target, env)?;
        if self.blocks[end].terminator.is_none() {
            self.terminate(
                end,
                Terminator::Jump {
                    target: merge,
                    args: tail.filter(|_| ty != Type::Unit).into_iter().collect(),
                },
            )?;
        }
        Ok(())
    }

    fn lower_loop_body(
        &mut self,
        body: &HirBlock,
        entry: BlockId,
        exit: BlockId,
        env: &mut HashMap<String, VarLoc>,
    ) -> Result<Option<BlockId>> {
        self.loops.push(LoopScope {
            exit,
            continue_target: None,
            scope_depth: self.cleanups.len(),
        });
        let (_, end) = self.lower_block(body, entry, env)?;
        let scope = self.loops.pop().unwrap();
        let falls_through = self.blocks[end].terminator.is_none();
        if let Some(target) = scope.continue_target {
            if falls_through {
                self.terminate(
                    end,
                    Terminator::Jump {
                        target,
                        args: vec![],
                    },
                )?;
            }
            Ok(Some(target))
        } else {
            Ok(falls_through.then_some(end))
        }
    }

    fn region_call(&mut self, block: BlockId, name: &str, args: Vec<ValueId>) -> ValueId {
        let dst = self.value(Type::I64);
        self.inst(
            block,
            MirInst::Call {
                dst,
                function: name.into(),
                args,
            },
        );
        dst
    }

    // A loop has no result and buffers and handler state hold only integers.
    // The only strings that can escape an iteration are in outer mutable
    // bindings. Partition these roots to the front of the region before
    // truncating it. The original mark stays fixed across all iterations.
    fn finish_region(&mut self, before: BlockId, backedge: BlockId, env: &HashMap<String, VarLoc>) {
        if !self.string_regions {
            return;
        }
        let mut mark = self.region_call(before, "str_mark.", vec![]);
        let mut roots = env
            .values()
            .filter_map(|loc| match *loc {
                VarLoc::Local(id)
                    if self.locals[id] == Type::CStr || self.locals[id].is_aggregate() =>
                {
                    Some(id)
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        roots.sort_unstable();
        for local in roots {
            let ty = self.locals[local];
            let value = self.local_get(backedge, local, ty);
            mark = self.region_call(backedge, &keep_name(ty), vec![mark, value]);
        }
        self.region_call(backedge, "str_reset.", vec![mark]);
    }

    fn lower_stmt(
        &mut self,
        statement: &HirStmt,
        current: BlockId,
        env: &mut HashMap<String, VarLoc>,
        introduced: &mut Vec<String>,
    ) -> Result<BlockId> {
        match statement {
            HirStmt::Let(binding) => self.lower_let(binding, current, env, introduced),
            HirStmt::Assign(assign) => {
                let (value, end) = self.lower_expr(&assign.value, current, env)?;
                let Some(VarLoc::Local(local)) = env.get(&assign.name).copied() else {
                    return Err(Error::new(format!(
                        "internal assignment target {} is not mutable",
                        assign.name
                    )));
                };
                if assign.offsets.is_empty() {
                    self.inst(end, MirInst::LocalSet { local, value });
                } else {
                    self.inst(
                        end,
                        MirInst::FieldSet {
                            local,
                            offsets: assign.offsets.clone(),
                            value,
                        },
                    );
                }
                Ok(end)
            }
            HirStmt::IndexAssign(assign) => self.lower_index_assign(assign, current, env),
            HirStmt::Break(_) | HirStmt::Continue(_) => {
                let scope = *self
                    .loops
                    .last()
                    .ok_or_else(|| Error::new("internal missing loop target"))?;
                let target = if matches!(statement, HirStmt::Break(_)) {
                    scope.exit
                } else if let Some(target) = scope.continue_target {
                    target
                } else {
                    // Share region cleanup and the for-loop increment with normal fallthrough.
                    let target = self.block();
                    self.loops.last_mut().unwrap().continue_target = Some(target);
                    target
                };
                self.emit_cleanups(current, scope.scope_depth);
                self.terminate(
                    current,
                    Terminator::Jump {
                        target,
                        args: vec![],
                    },
                )?;
                Ok(current)
            }
            HirStmt::While(condition, body) => {
                let header = self.block();
                let body_block = self.block();
                let exit = self.block();
                self.terminate(
                    current,
                    Terminator::Jump {
                        target: header,
                        args: vec![],
                    },
                )?;
                let (condition, end) = self.lower_expr(condition, header, env)?;
                self.terminate(
                    end,
                    Terminator::Branch {
                        condition,
                        then_target: body_block,
                        then_args: vec![],
                        else_target: exit,
                        else_args: vec![],
                    },
                )?;
                let Some(end) = self.lower_loop_body(body, body_block, exit, env)? else {
                    return Ok(exit);
                };
                self.finish_region(current, end, env);
                self.terminate(
                    end,
                    Terminator::Jump {
                        target: header,
                        args: vec![],
                    },
                )?;
                Ok(exit)
            }
            HirStmt::For(loop_stmt) => self.lower_for(loop_stmt, current, env),
            HirStmt::Eval(value) => {
                let (_, end) = self.lower_expr(value, current, env)?;
                Ok(end)
            }
            HirStmt::FrameStore { offset, value, .. } => {
                let (frame, current) = self.lower_var(FRAME_PARAM, current, env)?;
                let (value, end) = self.lower_expr(value, current, env)?;
                self.inst(
                    end,
                    MirInst::FrameStore {
                        frame,
                        offset: *offset,
                        value,
                    },
                );
                Ok(end)
            }
        }
    }

    fn lower_let(
        &mut self,
        binding: &HirLet,
        current: BlockId,
        env: &mut HashMap<String, VarLoc>,
        introduced: &mut Vec<String>,
    ) -> Result<BlockId> {
        let (value, end) = self.lower_expr(&binding.value, current, env)?;
        let location = if binding.mutable {
            let local = self.local(binding.value.ty);
            self.inst(end, MirInst::LocalSet { local, value });
            self.record_debug_var(
                &binding.name,
                binding.value.ty,
                false,
                DebugVarSource::Local(local),
                binding.span.start as u32,
            );
            VarLoc::Local(local)
        } else {
            self.record_debug_var(
                &binding.name,
                binding.value.ty,
                false,
                DebugVarSource::Ssa(value),
                binding.span.start as u32,
            );
            VarLoc::Ssa(value)
        };
        if binding.value.ty.is_buffer() {
            self.cleanups.push(MirInst::BufferFree { buffer: value });
        }
        env.insert(binding.name.clone(), location);
        introduced.push(binding.name.clone());
        Ok(end)
    }

    fn lower_index_assign(
        &mut self,
        assign: &HirIndexAssign,
        current: BlockId,
        env: &mut HashMap<String, VarLoc>,
    ) -> Result<BlockId> {
        let (buffer, current) = self.lower_var(&assign.name, current, env)?;
        let (index, current) = self.lower_expr(&assign.index, current, env)?;
        let (value, end) = match assign.op {
            Some(op) => {
                let loaded = self.value(Type::I64);
                self.inst(
                    current,
                    MirInst::BufferLoad {
                        dst: loaded,
                        buffer,
                        index,
                    },
                );
                let (value, current) = self.lower_expr(&assign.value, current, env)?;
                if matches!(op, BinOp::Div | BinOp::Rem) {
                    self.checked_division(op, Type::I64, loaded, value, current)?
                } else {
                    (
                        self.binary_inst(current, Type::I64, op, loaded, value),
                        current,
                    )
                }
            }
            None => self.lower_expr(&assign.value, current, env)?,
        };
        self.inst(
            end,
            MirInst::BufferStore {
                buffer,
                index,
                value,
            },
        );
        Ok(end)
    }

    fn lower_for(
        &mut self,
        loop_stmt: &HirFor,
        current: BlockId,
        env: &mut HashMap<String, VarLoc>,
    ) -> Result<BlockId> {
        let (start, current) = self.lower_expr(&loop_stmt.start, current, env)?;
        let (end_value, current) = self.lower_expr(&loop_stmt.end, current, env)?;
        let loop_local = self.local(Type::I64);
        self.record_debug_var(
            &loop_stmt.name,
            Type::I64,
            false,
            DebugVarSource::Local(loop_local),
            loop_stmt.span.start as u32,
        );
        self.inst(
            current,
            MirInst::LocalSet {
                local: loop_local,
                value: start,
            },
        );
        let header = self.block();
        let body_block = self.block();
        let exit = self.block();
        self.terminate(
            current,
            Terminator::Jump {
                target: header,
                args: Vec::new(),
            },
        )?;

        let index_value = self.local_get(header, loop_local, Type::I64);
        let condition = self.binary_inst(header, Type::Bool, BinOp::Lt, index_value, end_value);
        self.terminate(
            header,
            Terminator::Branch {
                condition,
                then_target: body_block,
                then_args: Vec::new(),
                else_target: exit,
                else_args: Vec::new(),
            },
        )?;

        let mut body_env = env.clone();
        body_env.insert(loop_stmt.name.clone(), VarLoc::Local(loop_local));
        let Some(body_end) =
            self.lower_loop_body(&loop_stmt.body, body_block, exit, &mut body_env)?
        else {
            return Ok(exit);
        };
        self.finish_region(current, body_end, env);
        let current_index = self.local_get(body_end, loop_local, Type::I64);
        let one = self.const_int(body_end, 1);
        let next_index = self.binary_inst(body_end, Type::I64, BinOp::Add, current_index, one);
        self.inst(
            body_end,
            MirInst::LocalSet {
                local: loop_local,
                value: next_index,
            },
        );
        self.terminate(
            body_end,
            Terminator::Jump {
                target: header,
                args: Vec::new(),
            },
        )?;
        Ok(exit)
    }

    fn lower_var(
        &mut self,
        name: &str,
        current: BlockId,
        env: &mut HashMap<String, VarLoc>,
    ) -> Result<(ValueId, BlockId)> {
        match env.get(name).copied() {
            Some(VarLoc::Ssa(value)) => Ok((value, current)),
            Some(VarLoc::Local(local)) => {
                let ty = self
                    .locals
                    .get(local)
                    .copied()
                    .ok_or_else(|| Error::new("internal invalid MIR local"))?;
                Ok((self.local_get(current, local, ty), current))
            }
            None => Err(Error::new(format!("internal missing variable {name}"))),
        }
    }

    /// `perform Effect::op(args)`. The value a handler resumes with becomes the
    /// expression result; an aborting handler records the frame and unwinds.
    fn lower_perform(
        &mut self,
        effect: usize,
        op: usize,
        args: &[HirExpr],
        current: BlockId,
        env: &mut HashMap<String, VarLoc>,
    ) -> Result<(ValueId, BlockId)> {
        let mut values = Vec::new();
        let mut current = current;
        for arg in args {
            let (value, next) = self.lower_expr(arg, current, env)?;
            values.push(value);
            current = next;
        }
        let frame = self.value(Type::I64);
        self.inst(current, MirInst::EffectFind { dst: frame, effect });
        let zero = self.const_int(current, 0);
        let missing = self.binary_inst(current, Type::Bool, BinOp::Eq, frame, zero);
        let dispatch = self.block();
        let unhandled = self.block();
        self.terminate(
            current,
            Terminator::Branch {
                condition: missing,
                then_target: unhandled,
                then_args: Vec::new(),
                else_target: dispatch,
                else_args: Vec::new(),
            },
        )?;
        // Code 4 is the runtime's "unhandled effect" diagnostic.
        self.terminate(unhandled, Terminator::RuntimeError { code: 4 })?;

        let dispatch_symbol = self
            .dispatch_symbol(effect, op)?
            .ok_or_else(|| Error::new("internal missing effect operation"))?;
        self.inst(
            dispatch,
            MirInst::EffectDispatch {
                frame,
                dispatch: dispatch_symbol,
                args: values,
            },
        );
        // An arm may itself abort to a frame further out, which sets the abort
        // state without touching this frame's tag.
        let resumed = self.check_abort(dispatch)?;
        let tag = self.value(Type::I64);
        self.inst(
            resumed,
            MirInst::FrameLoad {
                dst: tag,
                frame,
                offset: FRAME_TAG_WORD,
            },
        );
        let zero = self.const_int(resumed, 0);
        let aborting = self.binary_inst(resumed, Type::Bool, BinOp::Ne, tag, zero);
        let abort = self.block();
        let value = self.block();
        self.terminate(
            resumed,
            Terminator::Branch {
                condition: aborting,
                then_target: abort,
                then_args: Vec::new(),
                else_target: value,
                else_args: Vec::new(),
            },
        )?;
        let aborting_value = self.value(Type::I64);
        self.inst(
            abort,
            MirInst::FrameLoad {
                dst: aborting_value,
                frame,
                offset: FRAME_VALUE_WORD,
            },
        );
        self.inst(
            abort,
            MirInst::EffectAbort {
                frame,
                value: aborting_value,
            },
        );
        let target = self.propagate_target()?;
        self.terminate(
            abort,
            Terminator::Jump {
                target,
                args: Vec::new(),
            },
        )?;
        let resumed_value = self.value(Type::I64);
        self.inst(
            value,
            MirInst::FrameLoad {
                dst: resumed_value,
                frame,
                offset: FRAME_VALUE_WORD,
            },
        );
        Ok((resumed_value, value))
    }

    /// `handle { body } with { ... }`. The frame lives in this function's stack,
    /// so entering and leaving a handler costs two runtime calls and no
    /// allocation.
    fn lower_handle(
        &mut self,
        handle: &HirHandle,
        current: BlockId,
        env: &mut HashMap<String, VarLoc>,
    ) -> Result<(ValueId, BlockId)> {
        let mut captures = Vec::with_capacity(handle.captures.len());
        let mut current = current;
        for capture in &handle.captures {
            let (value, next) = self.lower_var(&capture.name, current, env)?;
            captures.push(value);
            current = next;
        }
        let frame = self.value(Type::I64);
        let unwind = self.block();
        self.inst(
            current,
            MirInst::HandlerEnter {
                dst: frame,
                effect: handle.effect,
                site: handle.site,
                captures,
                unwind,
            },
        );
        self.propagate.push(unwind);
        self.cleanups.push(MirInst::HandlerExit { frame });
        let lowered = self.lower_block(&handle.body, current, env);
        self.cleanups.pop();
        self.propagate.pop();
        let (body_value, body_end) = lowered?;
        let body_value =
            body_value.ok_or_else(|| Error::new("internal handler body without a value"))?;
        let merge = self.block();

        let normal = self.write_back_captures(frame, handle, body_end, env)?;
        self.inst(normal, MirInst::HandlerExit { frame });
        self.terminate(
            normal,
            Terminator::Jump {
                target: merge,
                args: vec![body_value],
            },
        )?;

        // An abort unwinds here: detach the frame, then claim the payload only
        // when this frame is the one that aborted.
        let unwound = self.write_back_captures(frame, handle, unwind, env)?;
        self.inst(unwound, MirInst::HandlerExit { frame });
        let pending = self.value(Type::I64);
        self.inst(unwound, MirInst::EffectPending { dst: pending });
        let ours = self.binary_inst(unwound, Type::Bool, BinOp::Eq, pending, frame);
        let target = self.propagate_target()?;
        let claimed = self.block();
        self.terminate(
            unwound,
            Terminator::Branch {
                condition: ours,
                then_target: claimed,
                then_args: Vec::new(),
                else_target: target,
                else_args: Vec::new(),
            },
        )?;
        let taken = self.value(Type::I64);
        self.inst(claimed, MirInst::EffectTake { dst: taken });
        self.terminate(
            claimed,
            Terminator::Jump {
                target: merge,
                args: vec![taken],
            },
        )?;

        let dst = self.value(Type::I64);
        if let Some(block) = self.blocks.get_mut(merge) {
            block.params.push(dst);
        }
        Ok((dst, merge))
    }

    /// Copy handler frame slots back into the enclosing mutable bindings, so a
    /// handler that updates captured state is visible after the `handle`.
    fn write_back_captures(
        &mut self,
        frame: ValueId,
        handle: &HirHandle,
        current: BlockId,
        env: &mut HashMap<String, VarLoc>,
    ) -> Result<BlockId> {
        let current = current;
        for capture in &handle.captures {
            if !capture.mutable {
                continue;
            }
            let Some(VarLoc::Local(local)) = env.get(&capture.name).copied() else {
                continue;
            };
            let value = self.value(Type::I64);
            self.inst(
                current,
                MirInst::FrameLoad {
                    dst: value,
                    frame,
                    offset: capture.offset,
                },
            );
            self.inst(current, MirInst::LocalSet { local, value });
        }
        Ok(current)
    }

    fn dispatch_symbol(&self, effect: usize, op: usize) -> Result<Option<String>> {
        Ok(self
            .effects
            .get(effect)
            .and_then(|effect| effect.ops.get(op))
            .map(|op| op.dispatch.clone()))
    }

    fn lower_call_args(
        &mut self,
        args: &[HirExpr],
        mut end: BlockId,
        env: &mut HashMap<String, VarLoc>,
    ) -> Result<(Vec<ValueId>, BlockId)> {
        let mut values = Vec::with_capacity(args.len());
        for arg in args {
            let (value, next) = self.lower_expr(arg, end, env)?;
            values.push(value);
            end = next;
        }
        Ok((values, end))
    }

    fn lower_expr(
        &mut self,
        expr: &HirExpr,
        current: BlockId,
        env: &mut HashMap<String, VarLoc>,
    ) -> Result<(ValueId, BlockId)> {
        match &expr.kind {
            HirExprKind::Struct(fields) | HirExprKind::Variant(_, fields) => {
                let mut end = current;
                let mut values = Vec::new();
                for (offset, field) in fields {
                    let (value, next) = self.lower_expr(field, end, env)?;
                    values.push((*offset, value));
                    end = next;
                }
                let dst = self.value(expr.ty);
                let inst = if let HirExprKind::Variant(tag, _) = &expr.kind {
                    MirInst::Variant {
                        dst,
                        tag: *tag,
                        fields: values,
                    }
                } else {
                    MirInst::Struct {
                        dst,
                        fields: values,
                    }
                };
                self.inst(end, inst);
                Ok((dst, end))
            }
            HirExprKind::Try {
                value,
                success_tag,
                failure_tag,
                error_type,
                return_tag,
                return_type,
            } => {
                let (base, test) = self.lower_expr(value, current, env)?;
                let tag = self.value(Type::I64);
                self.inst(test, MirInst::Tag { dst: tag, base });
                let expected = self.const_int(test, *success_tag as i64);
                let condition = self.binary_inst(test, Type::Bool, BinOp::Eq, tag, expected);
                let success = self.block();
                let failure = self.block();
                self.terminate(
                    test,
                    Terminator::Branch {
                        condition,
                        then_target: success,
                        then_args: Vec::new(),
                        else_target: failure,
                        else_args: Vec::new(),
                    },
                )?;

                // The sole payload follows the tag. Build the caller's variant
                // because its tag order and success payload size may differ.
                let mut fields = Vec::new();
                if let Some(ty) = error_type {
                    let dst = self.value(*ty);
                    self.inst(
                        failure,
                        MirInst::Payload {
                            dst,
                            base,
                            tag: *failure_tag,
                            offset: 1,
                        },
                    );
                    fields.push((1, dst));
                }
                let result = self.value(*return_type);
                self.inst(
                    failure,
                    MirInst::Variant {
                        dst: result,
                        tag: *return_tag,
                        fields,
                    },
                );
                self.emit_cleanups(failure, 0);
                self.terminate(failure, Terminator::Return { value: result })?;

                let dst = self.value(expr.ty);
                self.inst(
                    success,
                    MirInst::Payload {
                        dst,
                        base,
                        tag: *success_tag,
                        offset: 1,
                    },
                );
                Ok((dst, success))
            }
            HirExprKind::Match(value, arms) => {
                let (base, mut test) = self.lower_expr(value, current, env)?;
                let tag = self.value(Type::I64);
                self.inst(test, MirInst::Tag { dst: tag, base });
                let merge = self.block();
                for (i, arm) in arms.iter().enumerate() {
                    // Exhaustiveness makes the last arm unconditional.
                    let target = if i + 1 == arms.len() {
                        test
                    } else {
                        let expected = arm
                            .tag
                            .ok_or_else(|| Error::new("internal non-final wildcard"))?;
                        let expected = self.const_int(test, expected as i64);
                        let condition =
                            self.binary_inst(test, Type::Bool, BinOp::Eq, tag, expected);
                        let then_target = self.block();
                        let else_target = self.block();
                        self.terminate(
                            test,
                            Terminator::Branch {
                                condition,
                                then_target,
                                else_target,
                                then_args: Vec::new(),
                                else_args: Vec::new(),
                            },
                        )?;
                        test = else_target;
                        then_target
                    };
                    let mut arm_env = env.clone();
                    if let Some(tag) = arm.tag {
                        for (name, offset, ty) in &arm.bindings {
                            let dst = self.value(*ty);
                            self.inst(
                                target,
                                MirInst::Payload {
                                    dst,
                                    base,
                                    tag,
                                    offset: *offset,
                                },
                            );
                            self.record_debug_var(
                                name,
                                *ty,
                                false,
                                DebugVarSource::Ssa(dst),
                                self.location,
                            );
                            arm_env.insert(name.clone(), VarLoc::Ssa(dst));
                        }
                    }
                    self.lower_arm(&arm.body, target, &mut arm_env, merge, expr.ty)?;
                }
                if expr.ty == Type::Unit {
                    return Ok((self.const_typed(merge, Type::Unit, 0), merge));
                }
                let dst = self.value(expr.ty);
                self.blocks[merge].params.push(dst);
                Ok((dst, merge))
            }
            HirExprKind::Field(base, offset) => {
                let (base, end) = self.lower_expr(base, current, env)?;
                let dst = self.value(expr.ty);
                self.inst(
                    end,
                    MirInst::FieldGet {
                        dst,
                        base,
                        offset: *offset,
                    },
                );
                Ok((dst, end))
            }
            HirExprKind::Int(value) => Ok((self.const_int(current, *value), current)),
            HirExprKind::Float(value) => {
                let dst = self.value(Type::F64);
                self.inst(current, MirInst::FloatConst { dst, value: *value });
                Ok((dst, current))
            }
            HirExprKind::Bool(value) => Ok((
                self.const_typed(current, Type::Bool, i64::from(*value)),
                current,
            )),
            HirExprKind::CStr(value) => {
                let dst = self.value(Type::CStr);
                self.inst(
                    current,
                    MirInst::CStr {
                        dst,
                        value: value.clone(),
                    },
                );
                Ok((dst, current))
            }
            HirExprKind::Var(name) => self.lower_var(name, current, env),
            HirExprKind::Unary(op, input) => {
                let (input, end) = self.lower_expr(input, current, env)?;
                let dst = self.value(expr.ty);
                self.inst(
                    end,
                    MirInst::Unary {
                        dst,
                        op: *op,
                        value: input,
                    },
                );
                Ok((dst, end))
            }
            HirExprKind::Binary(op, left, right) => {
                let (left, middle) = self.lower_expr(left, current, env)?;
                // Preserve the left value on the short path. The other edge
                // alone may evaluate the right operand, including its effects.
                if matches!(op, BinOp::And | BinOp::Or) {
                    let rhs = self.block();
                    let merge = self.block();
                    let dst = self.value(Type::Bool);
                    self.blocks[merge].params.push(dst);
                    let (mut yes, mut no) = ((rhs, vec![]), (merge, vec![left]));
                    if *op == BinOp::Or {
                        std::mem::swap(&mut yes, &mut no);
                    }
                    self.terminate(
                        middle,
                        Terminator::Branch {
                            condition: left,
                            then_target: yes.0,
                            then_args: yes.1,
                            else_target: no.0,
                            else_args: no.1,
                        },
                    )?;
                    let (value, end) = self.lower_expr(right, rhs, env)?;
                    self.terminate(
                        end,
                        Terminator::Jump {
                            target: merge,
                            args: vec![value],
                        },
                    )?;
                    return Ok((dst, merge));
                }
                let (right, end) = self.lower_expr(right, middle, env)?;
                if expr.ty == Type::I64 && matches!(op, BinOp::Div | BinOp::Rem) {
                    self.checked_division(*op, expr.ty, left, right, end)
                } else {
                    let dst = self.binary_inst(end, expr.ty, *op, left, right);
                    Ok((dst, end))
                }
            }
            HirExprKind::FuncAddr(function) => {
                let dst = self.value(expr.ty);
                self.inst(
                    current,
                    MirInst::FuncAddr {
                        dst,
                        function: function.clone(),
                    },
                );
                Ok((dst, current))
            }
            HirExprKind::CallIndirect(callee, args) => {
                let (callee, end) = self.lower_expr(callee, current, env)?;
                let (args, end) = self.lower_call_args(args, end, env)?;
                let dst = self.value(expr.ty);
                self.inst(end, MirInst::CallIndirect { dst, callee, args });
                Ok((dst, end))
            }
            HirExprKind::Call(function, args) => {
                let (values, end) = self.lower_call_args(args, current, env)?;
                let dst = self.value(expr.ty);
                self.inst(
                    end,
                    MirInst::Call {
                        dst,
                        function: function.clone(),
                        args: values,
                    },
                );
                // A callee that can reach a `perform` may leave through a
                // handler abort, so its result is only usable when no abort is
                // pending. Pure callees need no check.
                if self.abortable.contains(function.as_str()) {
                    let end = self.check_abort(end)?;
                    return Ok((dst, end));
                }
                Ok((dst, end))
            }
            HirExprKind::BytesOf(base) => {
                let (string, current) = self.lower_expr(base, current, env)?;
                let dst = self.value(expr.ty);
                self.inst(current, MirInst::BytesOf { dst, string });
                Ok((dst, current))
            }
            HirExprKind::Subslice(base, start, end) => {
                let (buffer, current) = self.lower_expr(base, current, env)?;
                let (start, current) = self.lower_expr(start, current, env)?;
                let (end, current) = self.lower_expr(end, current, env)?;
                let dst = self.value(expr.ty);
                self.inst(current, MirInst::Subslice { dst, buffer, start, end });
                Ok((dst, current))
            }
            HirExprKind::Index(base, index) => {
                let (buffer, current) = self.lower_expr(base, current, env)?;
                let (index, end) = self.lower_expr(index, current, env)?;
                let dst = self.value(Type::I64);
                self.inst(end, MirInst::BufferLoad { dst, buffer, index });
                Ok((dst, end))
            }
            HirExprKind::Len(base) => {
                let (buffer, end) = self.lower_expr(base, current, env)?;
                let dst = self.value(Type::I64);
                self.inst(end, MirInst::BufferLen { dst, buffer });
                Ok((dst, end))
            }
            HirExprKind::Buffer(len, fill) => {
                let (len, current) = self.lower_expr(len, current, env)?;
                let (fill, end) = self.lower_expr(fill, current, env)?;
                let dst = self.value(expr.ty);
                self.inst(end, MirInst::BufferAlloc { dst, len, fill });
                Ok((dst, end))
            }
            HirExprKind::ReadByte => {
                let dst = self.value(Type::I64);
                self.inst(current, MirInst::ReadByte { dst });
                Ok((dst, current))
            }
            HirExprKind::WriteByte(byte) => {
                let (byte, end) = self.lower_expr(byte, current, env)?;
                let dst = self.value(Type::I64);
                self.inst(end, MirInst::WriteByte { dst, byte });
                Ok((dst, end))
            }
            HirExprKind::Arg(index) => {
                let (index, end) = self.lower_expr(index, current, env)?;
                let dst = self.value(Type::I64);
                self.inst(end, MirInst::Arg { dst, index });
                Ok((dst, end))
            }
            HirExprKind::Perform(effect, op, args) => {
                self.lower_perform(*effect, *op, args, current, env)
            }
            HirExprKind::Handle(handle) => self.lower_handle(handle, current, env),
            HirExprKind::Resume { abort, value } => {
                let (frame, current) = self.lower_var(FRAME_PARAM, current, env)?;
                let (value, end) = self.lower_expr(value, current, env)?;
                let tag = self.const_int(end, i64::from(*abort));
                self.inst(
                    end,
                    MirInst::FrameStore {
                        frame,
                        offset: FRAME_TAG_WORD,
                        value: tag,
                    },
                );
                self.inst(
                    end,
                    MirInst::FrameStore {
                        frame,
                        offset: FRAME_VALUE_WORD,
                        value,
                    },
                );
                let dst = self.const_typed(end, Type::Unit, 0);
                Ok((dst, end))
            }
            HirExprKind::FrameLoad(offset) => {
                let (frame, end) = self.lower_var(FRAME_PARAM, current, env)?;
                let dst = self.value(Type::I64);
                self.inst(
                    end,
                    MirInst::FrameLoad {
                        dst,
                        frame,
                        offset: *offset,
                    },
                );
                Ok((dst, end))
            }
            HirExprKind::If(condition, then_block, else_block) => {
                let unit = expr.ty == Type::Unit;
                let (condition, branch_block) = self.lower_expr(condition, current, env)?;
                let then_target = self.block();
                let else_target = self.block();
                let merge = self.block();
                self.terminate(
                    branch_block,
                    Terminator::Branch {
                        condition,
                        then_target,
                        then_args: Vec::new(),
                        else_target,
                        else_args: Vec::new(),
                    },
                )?;

                self.lower_arm(then_block, then_target, &mut env.clone(), merge, expr.ty)?;
                self.lower_arm(else_block, else_target, &mut env.clone(), merge, expr.ty)?;

                if unit {
                    return Ok((self.const_typed(merge, Type::Unit, 0), merge));
                }
                let dst = self.value(expr.ty);
                if let Some(block) = self.blocks.get_mut(merge) {
                    block.params.push(dst);
                }
                Ok((dst, merge))
            }
        }
    }
}

// Dots cannot occur in source identifiers. Each aggregate gets a checked
// MIR signature, but all use the same pointer ABI in the backend.
fn keep_name(ty: Type) -> String {
    match ty {
        Type::Struct(id) | Type::Enum(id) => format!("str_keep.{id}"),
        _ => "str_keep.scalar".into(),
    }
}

pub fn build(hir: &HirProgram) -> Result<MirProgram> {
    build_with_debug(hir, false)
}

pub(super) fn build_with_debug(hir: &HirProgram, debug: bool) -> Result<MirProgram> {
    let abortable: std::collections::HashSet<String> = hir
        .functions
        .iter()
        .filter(|function| function.may_abort)
        .map(|function| function.name.clone())
        .collect();
    let mut structs = hir.structs.clone();
    let allocators = hir.string_allocators();
    if !allocators.is_empty() {
        for (name, params) in [("str_mark.", vec![]), ("str_reset.", vec![Type::I64])] {
            structs.runtime.insert(
                name.into(),
                Signature {
                    params,
                    result: Type::I64,
                },
            );
        }
    }
    let mut functions = Vec::new();
    for function in &hir.functions {
        let regions = allocators.contains(function.name.as_str());
        let mir = lower_function(function, &abortable, &hir.effects, regions, debug)?;
        if regions {
            for &ty in &mir.locals {
                if ty == Type::CStr || ty.is_aggregate() {
                    structs
                        .runtime
                        .entry(keep_name(ty))
                        .or_insert_with(|| Signature {
                            params: vec![Type::I64, ty],
                            result: Type::I64,
                        });
                }
            }
        }
        functions.push(mir);
    }
    let mut program = MirProgram {
        functions,
        effects: hir.effects.clone(),
        externs: hir.required_externs(),
        structs,
    };
    validate(&program)?;
    parallel::verify(&program, hir)?;
    // Fusion rebuilds callers from typed source, including any reductions
    // before the producer loop. Do this while callback signatures are still
    // the source signatures. Only afterwards switch to partition workers.
    if !debug {
        let recursive = opt::recursive_functions(&program);
        for (mir, caller) in program.functions.iter_mut().zip(&hir.functions) {
            if !recursive.contains(&caller.name) {
                if let Some(fused) = fusion::fuse(caller, hir) {
                    *mir = build_function(
                        &fused,
                        &abortable,
                        &hir.effects,
                        allocators.contains(caller.name.as_str()),
                    )?;
                }
            }
        }
    }
    if parallel::lower(&mut program)? {
        validate(&program)?;
        parallel::verify(&program, hir)?;
    }
    // Fusion and SSA rewrites discard instruction identity and source offsets.
    if debug {
        return Ok(program);
    }
    // Optimizing rewrites SSA numbering and the control-flow graph, so the
    // optimized program is proven again against the same verifier and the same
    // ownership analysis instead of trusting the passes. The affine reduction
    // runs after the other passes, once constant folding has simplified the
    // loop bodies it matches, and is covered by the same re-proof.
    opt::optimize(&mut program);
    affine::optimize(&mut program);
    validate(&program)?;
    parallel::verify(&program, hir)?;
    Ok(program)
}

fn build_function(
    function: &HirFunction,
    abortable: &std::collections::HashSet<String>,
    effects: &[EffectInfo],
    regions: bool,
) -> Result<MirFunction> {
    lower_function(function, abortable, effects, regions, false)
}

fn lower_function(
    function: &HirFunction,
    abortable: &std::collections::HashSet<String>,
    effects: &[EffectInfo],
    regions: bool,
    debug: bool,
) -> Result<MirFunction> {
    let mut builder = Builder::new(abortable, effects);
    builder.location = function.span.start as u32;
    if debug && !function.span.is_empty() {
        builder.debug = Some(DebugLocations {
            entry: builder.location,
            ..Default::default()
        });
    }
    builder.string_regions = regions;
    let entry = builder.block();
    // Every function can be left by an unwinding handler abort; only calls to
    // abortable callees and `perform` reach this epilogue.
    let epilogue = builder.block();
    builder.terminate(epilogue, Terminator::Propagate)?;
    builder.propagate.push(epilogue);
    let mut env = HashMap::new();
    let mut params = Vec::new();
    for (name, ty) in &function.params {
        let value = builder.value(*ty);
        if let Some(block) = builder.blocks.get_mut(entry) {
            block.params.push(value);
        }
        builder.record_debug_var(
            name,
            *ty,
            true,
            DebugVarSource::Ssa(value),
            function.span.start as u32,
        );
        env.insert(name.clone(), VarLoc::Ssa(value));
        params.push(*ty);
    }
    let (result, end) = builder.lower_block(&function.body, entry, &mut env)?;
    let result = result.ok_or_else(|| Error::new("internal function body without result"))?;
    if let Some(tail) = &function.body.tail {
        builder.location = tail.span.start as u32;
    }
    builder.terminate(end, Terminator::Return { value: result })?;
    Ok(MirFunction {
        debug: builder.debug,
        name: function.name.clone(),
        params,
        return_type: function.return_type,
        values: builder.values,
        locals: builder.locals,
        blocks: builder.blocks,
    })
}

type Signatures<'a> = HashMap<&'a str, Signature>;

fn validate(program: &MirProgram) -> Result<()> {
    let signatures: Signatures = program
        .functions
        .iter()
        .map(|function| {
            (
                function.name.as_str(),
                Signature {
                    params: function.params.clone(),
                    result: function.return_type,
                },
            )
        })
        .chain(
            program
                .externs
                .iter()
                .map(|(name, external)| (name.as_str(), external.signature())),
        )
        .chain(
            program
                .structs
                .runtime
                .iter()
                .map(|(name, sig)| (name.as_str(), sig.clone())),
        )
        .collect();
    for function in &program.functions {
        // Expression values remain SSA even though mutable user variables are
        // explicit locals. Prove every SSA value is defined exactly once as a
        // block parameter or instruction destination, and every SSA use refers
        // to one of those definitions.
        let mut definitions = HashMap::<ValueId, usize>::new();
        for block in &function.blocks {
            for param in &block.params {
                *definitions.entry(*param).or_insert(0) += 1;
            }
            for inst in &block.instructions {
                if let Some(dst) = inst.destination() {
                    *definitions.entry(dst).or_insert(0) += 1;
                }
            }
        }
        for value in 0..function.values.len() {
            if definitions.get(&value).copied() != Some(1) {
                return Err(Error::new("internal MIR SSA definition count mismatch"));
            }
        }
        let value_type = |value: ValueId| -> Result<Type> {
            function
                .values
                .get(value)
                .copied()
                .ok_or_else(|| Error::new("internal MIR use without SSA definition"))
        };
        let check_use = |value: ValueId| -> Result<()> {
            if !definitions.contains_key(&value) {
                return Err(Error::new("internal MIR use without SSA definition"));
            }
            value_type(value).map(|_| ())
        };
        let check_local = |local: LocalId, ty: Type| -> Result<()> {
            if function.locals.get(local).copied() != Some(ty) {
                return Err(Error::new("internal MIR local type mismatch"));
            }
            Ok(())
        };
        let layout = |ty| {
            let Type::Struct(id) = ty else {
                return Err(Error::new("internal MIR expected struct"));
            };
            program
                .structs
                .layouts
                .get(id)
                .filter(|layout| layout.variants.is_empty())
                .ok_or_else(|| Error::new("internal MIR unknown struct"))
        };
        let enum_layout = |ty| {
            let Type::Enum(id) = ty else {
                return Err(Error::new("internal MIR expected enum"));
            };
            program
                .structs
                .layouts
                .get(id)
                .filter(|layout| !layout.variants.is_empty())
                .ok_or_else(|| Error::new("internal MIR unknown enum"))
        };
        let variant = |ty, tag: usize| {
            enum_layout(ty)?
                .variants
                .get(tag)
                .ok_or_else(|| Error::new("internal MIR invalid enum tag"))
        };
        let field_type = |ty, offset| {
            layout(ty)?
                .fields
                .iter()
                .find(|field| field.offset == offset)
                .map(|field| field.ty)
                .ok_or_else(|| Error::new("internal MIR invalid field offset"))
        };
        for block in &function.blocks {
            for inst in &block.instructions {
                match inst {
                    MirInst::Variant { dst, tag, fields } => {
                        let payload = &variant(value_type(*dst)?, *tag)?.payload;
                        if fields.len() != payload.len() {
                            return Err(Error::new("internal MIR enum payload count mismatch"));
                        }
                        for (&(offset, value), &(expected, ty)) in fields.iter().zip(payload) {
                            check_use(value)?;
                            if offset != expected || value_type(value)? != ty {
                                return Err(Error::new("internal MIR invalid enum payload"));
                            }
                        }
                    }
                    MirInst::Tag { dst, base } => {
                        check_use(*base)?;
                        enum_layout(value_type(*base)?)?;
                        if value_type(*dst)? != Type::I64 {
                            return Err(Error::new("internal MIR tag type mismatch"));
                        }
                    }
                    MirInst::Payload {
                        dst,
                        base,
                        tag,
                        offset,
                    } => {
                        check_use(*base)?;
                        if !variant(value_type(*base)?, *tag)?
                            .payload
                            .contains(&(*offset, value_type(*dst)?))
                        {
                            return Err(Error::new("internal MIR invalid enum payload read"));
                        }
                    }
                    MirInst::Struct { dst, fields } => {
                        let ty = value_type(*dst)?;
                        let mut seen = std::collections::HashSet::new();
                        if fields.len() != layout(ty)?.fields.len() {
                            return Err(Error::new("internal MIR field count mismatch"));
                        }
                        for &(offset, value) in fields {
                            check_use(value)?;
                            if !seen.insert(offset) || field_type(ty, offset)? != value_type(value)?
                            {
                                return Err(Error::new("internal MIR invalid struct initializer"));
                            }
                        }
                    }
                    MirInst::FieldGet { dst, base, offset } => {
                        check_use(*base)?;
                        if field_type(value_type(*base)?, *offset)? != value_type(*dst)? {
                            return Err(Error::new("internal MIR field read type mismatch"));
                        }
                    }
                    MirInst::FieldSet {
                        local,
                        offsets,
                        value,
                    } => {
                        check_use(*value)?;
                        let mut ty = *function
                            .locals
                            .get(*local)
                            .ok_or_else(|| Error::new("internal MIR invalid struct local"))?;
                        for &offset in offsets {
                            ty = field_type(ty, offset)?;
                        }
                        if offsets.is_empty() || ty != value_type(*value)? {
                            return Err(Error::new("internal MIR field write type mismatch"));
                        }
                    }
                    MirInst::CStr { dst, .. } => {
                        if value_type(*dst)? != Type::CStr {
                            return Err(Error::new("internal MIR invalid cstr type"));
                        }
                    }
                    MirInst::Const { dst, .. } => {
                        if !matches!(value_type(*dst)?, Type::I64 | Type::Bool | Type::Unit) {
                            return Err(Error::new("internal MIR invalid constant type"));
                        }
                    }
                    MirInst::FloatConst { dst, .. } => {
                        if value_type(*dst)? != Type::F64 {
                            return Err(Error::new("internal MIR invalid float constant type"));
                        }
                    }
                    MirInst::Unary { dst, value, op } => {
                        check_use(*value)?;
                        if value_type(*value)?.unary_result(*op) != Some(value_type(*dst)?) {
                            return Err(Error::new("internal MIR unary type mismatch"));
                        }
                    }
                    MirInst::Binary {
                        dst,
                        op,
                        left,
                        right,
                    } => {
                        check_use(*left)?;
                        check_use(*right)?;
                        if matches!(op, BinOp::And | BinOp::Or) {
                            return Err(Error::new(
                                "internal logical operator must be a MIR branch",
                            ));
                        }
                        let input = value_type(*left)?;
                        let result = input
                            .binary_result(*op)
                            .ok_or_else(|| Error::new("internal MIR invalid binary operand"))?;
                        if input != value_type(*right)? || result != value_type(*dst)? {
                            return Err(Error::new("internal MIR binary type mismatch"));
                        }
                    }
                    MirInst::FuncAddr {
                        function: name,
                        dst,
                    } => {
                        let signature = program
                            .structs
                            .function_signature(value_type(*dst)?)
                            .ok_or_else(|| {
                                Error::new("internal MIR invalid function pointer type")
                            })?;
                        if program.externs.contains_key(name)
                            || program.structs.runtime.contains_key(name)
                            || signatures.get(name.as_str()) != Some(signature)
                        {
                            return Err(Error::new(
                                "internal MIR function address signature mismatch",
                            ));
                        }
                    }
                    MirInst::Call { args, dst, .. } | MirInst::CallIndirect { args, dst, .. } => {
                        let signature = match inst {
                            MirInst::Call {
                                function: callee, ..
                            } => signatures.get(callee.as_str()).ok_or_else(|| {
                                Error::new("internal MIR call to missing function")
                            })?,
                            MirInst::CallIndirect { callee, .. } => {
                                check_use(*callee)?;
                                program
                                    .structs
                                    .function_signature(value_type(*callee)?)
                                    .ok_or_else(|| {
                                        Error::new("internal MIR call through non-function")
                                    })?
                            }
                            _ => unreachable!(),
                        };
                        if value_type(*dst)? != signature.result {
                            return Err(Error::new("internal MIR call return type mismatch"));
                        }
                        if signature.params.len() != args.len() {
                            return Err(Error::new("internal MIR call argument count mismatch"));
                        }
                        for (arg, expected) in args.iter().zip(&signature.params) {
                            check_use(*arg)?;
                            let actual = value_type(*arg)?;
                            let compatible = expected.accepts(actual);
                            if !compatible {
                                return Err(Error::new("internal MIR call argument type mismatch"));
                            }
                        }
                    }
                    MirInst::LocalGet { dst, local } => {
                        let ty = value_type(*dst)?;
                        check_local(*local, ty)?;
                    }
                    MirInst::LocalSet { local, value } => {
                        check_use(*value)?;
                        check_local(*local, value_type(*value)?)?;
                    }
                    MirInst::BytesOf { dst, string } => {
                        check_use(*string)?;
                        if value_type(*string)? != Type::CStr || value_type(*dst)? != Type::Slice(Elem::U8) {
                            return Err(Error::new("internal MIR bytes_of type mismatch"));
                        }
                    }
                    MirInst::Subslice { dst, buffer, start, end } => {
                        for value in [buffer, start, end] {
                            check_use(*value)?;
                        }
                        if value_type(*buffer)?.elem().map(Type::Slice) != Some(value_type(*dst)?)
                            || value_type(*start)? != Type::I64 || value_type(*end)? != Type::I64 {
                            return Err(Error::new("internal MIR subslice type mismatch"));
                        }
                    }
                    MirInst::BufferAlloc { dst, len, fill } => {
                        if !value_type(*dst)?.is_buffer()
                            || value_type(*len)? != Type::I64
                            || value_type(*fill)? != Type::I64
                        {
                            return Err(Error::new("internal MIR buffer allocation type mismatch"));
                        }
                        check_use(*len)?;
                        check_use(*fill)?;
                    }
                    MirInst::BufferLen { dst, buffer } => {
                        if value_type(*dst)? != Type::I64
                            || value_type(*buffer)?.elem().is_none()
                        {
                            return Err(Error::new("internal MIR len type mismatch"));
                        }
                        check_use(*buffer)?;
                    }
                    MirInst::BufferLoad { dst, buffer, index } => {
                        if value_type(*dst)? != Type::I64
                            || value_type(*buffer)?.elem().is_none()
                            || value_type(*index)? != Type::I64
                        {
                            return Err(Error::new("internal MIR load type mismatch"));
                        }
                        check_use(*buffer)?;
                        check_use(*index)?;
                    }
                    MirInst::BufferStore {
                        buffer,
                        index,
                        value,
                    } => {
                        if !value_type(*buffer)?.is_buffer()
                            || value_type(*index)? != Type::I64
                            || value_type(*value)? != Type::I64
                        {
                            return Err(Error::new("internal MIR store type mismatch"));
                        }
                        check_use(*buffer)?;
                        check_use(*index)?;
                        check_use(*value)?;
                    }
                    MirInst::BufferFree { buffer } => {
                        let buffer_type = value_type(*buffer)?;
                        if buffer_type.is_slice() {
                            return Err(Error::new("internal MIR free of a borrowed slice"));
                        }
                        if !buffer_type.is_buffer() {
                            return Err(Error::new("internal MIR free type mismatch"));
                        }
                        check_use(*buffer)?;
                    }
                    MirInst::ReadByte { dst } => {
                        if value_type(*dst)? != Type::I64 {
                            return Err(Error::new("internal MIR read_byte type mismatch"));
                        }
                    }
                    MirInst::WriteByte { dst, byte } => {
                        if value_type(*dst)? != Type::I64 || value_type(*byte)? != Type::I64 {
                            return Err(Error::new("internal MIR write_byte type mismatch"));
                        }
                        check_use(*byte)?;
                    }
                    MirInst::Arg { dst, index } => {
                        if value_type(*dst)? != Type::I64 || value_type(*index)? != Type::I64 {
                            return Err(Error::new("internal MIR arg type mismatch"));
                        }
                        check_use(*index)?;
                    }
                    MirInst::EffectFind { dst, effect } => {
                        if value_type(*dst)? != Type::I64 || *effect >= program.effects.len() {
                            return Err(Error::new("internal MIR invalid effect lookup"));
                        }
                    }
                    MirInst::EffectPending { dst } | MirInst::EffectTake { dst } => {
                        if value_type(*dst)? != Type::I64 {
                            return Err(Error::new("internal MIR invalid effect state"));
                        }
                    }
                    MirInst::EffectAbort { frame, value } => {
                        check_use(*frame)?;
                        check_use(*value)?;
                        if value_type(*frame)? != Type::I64 || value_type(*value)? != Type::I64 {
                            return Err(Error::new("internal MIR invalid effect abort"));
                        }
                    }
                    MirInst::EffectDispatch {
                        frame,
                        dispatch,
                        args,
                    } => {
                        check_use(*frame)?;
                        if value_type(*frame)? != Type::I64 {
                            return Err(Error::new("internal MIR invalid handler frame"));
                        }
                        let signature = signatures
                            .get(dispatch.as_str())
                            .ok_or_else(|| Error::new("internal MIR missing dispatch function"))?;
                        if signature.params.len() != args.len() + 1
                            || signature.params.iter().any(|ty| *ty != Type::I64)
                        {
                            return Err(Error::new("internal MIR dispatch arity mismatch"));
                        }
                        for arg in args {
                            check_use(*arg)?;
                            if value_type(*arg)? != Type::I64 {
                                return Err(Error::new("internal MIR dispatch argument mismatch"));
                            }
                        }
                    }
                    MirInst::HandlerEnter {
                        dst,
                        effect,
                        captures,
                        unwind,
                        ..
                    } => {
                        if value_type(*dst)? != Type::I64
                            || *effect >= program.effects.len()
                            || *unwind >= function.blocks.len()
                        {
                            return Err(Error::new("internal MIR invalid handler entry"));
                        }
                        for capture in captures {
                            check_use(*capture)?;
                            if value_type(*capture)? != Type::I64 {
                                return Err(Error::new("internal MIR handler capture mismatch"));
                            }
                        }
                    }
                    MirInst::HandlerExit { frame } => {
                        check_use(*frame)?;
                        if value_type(*frame)? != Type::I64 {
                            return Err(Error::new("internal MIR invalid handler exit"));
                        }
                    }
                    MirInst::FrameLoad { dst, frame, .. } => {
                        check_use(*frame)?;
                        if value_type(*frame)? != Type::I64 || value_type(*dst)? != Type::I64 {
                            return Err(Error::new("internal MIR frame load mismatch"));
                        }
                    }
                    MirInst::FrameStore { frame, value, .. } => {
                        check_use(*frame)?;
                        check_use(*value)?;
                        if value_type(*frame)? != Type::I64 || value_type(*value)? != Type::I64 {
                            return Err(Error::new("internal MIR frame store mismatch"));
                        }
                    }
                }
            }
        }
        for (block_index, block) in function.blocks.iter().enumerate() {
            let Some(terminator) = &block.terminator else {
                return Err(Error::new(format!(
                    "internal unterminated MIR block {}.{block_index}",
                    function.name
                )));
            };
            let check_target = |target: BlockId, args: &[ValueId]| -> Result<()> {
                let target_block = function
                    .blocks
                    .get(target)
                    .ok_or_else(|| Error::new("internal MIR branch to missing block"))?;
                if target_block.params.len() != args.len() {
                    return Err(Error::new("internal MIR jump argument count mismatch"));
                }
                for (param, arg) in target_block.params.iter().zip(args) {
                    let param_ty = function.values.get(*param);
                    let arg_ty = function.values.get(*arg);
                    if param_ty.is_none() || param_ty != arg_ty {
                        return Err(Error::new("internal MIR jump type mismatch"));
                    }
                }
                Ok(())
            };
            match terminator {
                Terminator::Jump { target, args } => {
                    for arg in args {
                        check_use(*arg)?;
                    }
                    check_target(*target, args)?;
                }
                Terminator::Branch {
                    condition,
                    then_target,
                    then_args,
                    else_target,
                    else_args,
                } => {
                    check_use(*condition)?;
                    for arg in then_args.iter().chain(else_args) {
                        check_use(*arg)?;
                    }
                    if function.values.get(*condition) != Some(&Type::Bool) {
                        return Err(Error::new("internal MIR branch condition is not bool"));
                    }
                    check_target(*then_target, then_args)?;
                    check_target(*else_target, else_args)?;
                }
                Terminator::Return { value } => {
                    check_use(*value)?;
                    if function.values.get(*value) != Some(&function.return_type) {
                        return Err(Error::new("internal MIR return type mismatch"));
                    }
                }
                Terminator::RuntimeError { .. } | Terminator::Propagate => {}
            }
        }
    }
    ownership::verify_program(program, &signatures)?;
    Ok(())
}
