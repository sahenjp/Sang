use super::error::{Error, Result};
use super::hir::{HirBlock, HirExpr, HirExprKind, HirFunction, HirProgram, Type};
use super::syntax::{BinOp, UnaryOp};
use std::collections::HashMap;

pub type BlockId = usize;
pub type ValueId = usize;

#[derive(Clone, Debug)]
pub struct MirProgram {
    pub functions: Vec<MirFunction>,
}

#[derive(Clone, Debug)]
pub struct MirFunction {
    pub name: String,
    pub params: Vec<Type>,
    pub return_type: Type,
    pub values: Vec<Type>,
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
    Const {
        dst: ValueId,
        value: i64,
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
    Call {
        dst: ValueId,
        function: String,
        args: Vec<ValueId>,
    },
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
}

struct Builder {
    values: Vec<Type>,
    blocks: Vec<MirBlock>,
}

impl Builder {
    fn new() -> Self {
        Self {
            values: Vec::new(),
            blocks: Vec::new(),
        }
    }

    fn value(&mut self, ty: Type) -> ValueId {
        self.values.push(ty);
        self.values.len() - 1
    }

    fn block(&mut self) -> BlockId {
        self.blocks.push(MirBlock {
            params: Vec::new(),
            instructions: Vec::new(),
            terminator: None,
        });
        self.blocks.len() - 1
    }

    fn inst(&mut self, block: BlockId, inst: MirInst) {
        if let Some(block) = self.blocks.get_mut(block) {
            block.instructions.push(inst);
        }
    }

    fn terminate(&mut self, block: BlockId, terminator: Terminator) -> Result<()> {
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
        let dst = self.value(Type::I64);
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

    fn lower_block(
        &mut self,
        block: &HirBlock,
        mut current: BlockId,
        env: &mut HashMap<String, ValueId>,
    ) -> Result<(ValueId, BlockId)> {
        for binding in &block.lets {
            let (value, end) = self.lower_expr(&binding.value, current, env)?;
            env.insert(binding.name.clone(), value);
            current = end;
        }
        self.lower_expr(&block.tail, current, env)
    }

    fn lower_expr(
        &mut self,
        expr: &HirExpr,
        current: BlockId,
        env: &mut HashMap<String, ValueId>,
    ) -> Result<(ValueId, BlockId)> {
        match &expr.kind {
            HirExprKind::Int(value) => Ok((self.const_int(current, *value), current)),
            HirExprKind::Var(name) => env
                .get(name)
                .copied()
                .map(|value| (value, current))
                .ok_or_else(|| Error::new(format!("internal missing variable {name}"))),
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
                let (right, end) = self.lower_expr(right, middle, env)?;
                if matches!(op, BinOp::Div | BinOp::Rem) {
                    self.checked_division(*op, expr.ty, left, right, end)
                } else {
                    let dst = self.binary_inst(end, expr.ty, *op, left, right);
                    Ok((dst, end))
                }
            }
            HirExprKind::Call(function, args) => {
                let mut values = Vec::new();
                let mut end = current;
                for arg in args {
                    let (value, next) = self.lower_expr(arg, end, env)?;
                    values.push(value);
                    end = next;
                }
                let dst = self.value(Type::I64);
                self.inst(
                    end,
                    MirInst::Call {
                        dst,
                        function: function.clone(),
                        args: values,
                    },
                );
                Ok((dst, end))
            }
            HirExprKind::If(condition, then_block, else_block) => {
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

                let mut then_env = env.clone();
                let (then_value, then_end) =
                    self.lower_block(then_block, then_target, &mut then_env)?;
                self.terminate(
                    then_end,
                    Terminator::Jump {
                        target: merge,
                        args: vec![then_value],
                    },
                )?;

                let mut else_env = env.clone();
                let (else_value, else_end) =
                    self.lower_block(else_block, else_target, &mut else_env)?;
                self.terminate(
                    else_end,
                    Terminator::Jump {
                        target: merge,
                        args: vec![else_value],
                    },
                )?;

                let dst = self.value(expr.ty);
                if let Some(block) = self.blocks.get_mut(merge) {
                    block.params.push(dst);
                }
                Ok((dst, merge))
            }
        }
    }
}

pub fn build(program: &HirProgram) -> Result<MirProgram> {
    let mut functions = Vec::new();
    for function in &program.functions {
        functions.push(build_function(function)?);
    }
    let program = MirProgram { functions };
    validate(&program)?;
    Ok(program)
}

fn build_function(function: &HirFunction) -> Result<MirFunction> {
    let mut builder = Builder::new();
    let entry = builder.block();
    let mut env = HashMap::new();
    let mut params = Vec::new();
    for (name, ty) in &function.params {
        let value = builder.value(*ty);
        if let Some(block) = builder.blocks.get_mut(entry) {
            block.params.push(value);
        }
        env.insert(name.clone(), value);
        params.push(*ty);
    }
    let (result, end) = builder.lower_block(&function.body, entry, &mut env)?;
    builder.terminate(end, Terminator::Return { value: result })?;
    Ok(MirFunction {
        name: function.name.clone(),
        params,
        return_type: function.return_type,
        values: builder.values,
        blocks: builder.blocks,
    })
}

fn validate(program: &MirProgram) -> Result<()> {
    for function in &program.functions {
        // Cranelift consumes SSA values. Before emission, prove the MIR shape is
        // single-assignment: every value is defined exactly once as either a
        // block parameter or an instruction destination, and every use refers
        // to one of those definitions.
        let mut definitions = HashMap::<ValueId, usize>::new();
        for block in &function.blocks {
            for param in &block.params {
                *definitions.entry(*param).or_insert(0) += 1;
            }
            for inst in &block.instructions {
                let dst = match inst {
                    MirInst::Const { dst, .. }
                    | MirInst::Unary { dst, .. }
                    | MirInst::Binary { dst, .. }
                    | MirInst::Call { dst, .. } => *dst,
                };
                *definitions.entry(dst).or_insert(0) += 1;
            }
        }
        for value in 0..function.values.len() {
            if definitions.get(&value).copied() != Some(1) {
                return Err(Error::new("internal MIR SSA definition count mismatch"));
            }
        }
        let check_use = |value: ValueId| -> Result<()> {
            if !definitions.contains_key(&value) {
                return Err(Error::new("internal MIR use without SSA definition"));
            }
            Ok(())
        };
        for block in &function.blocks {
            for inst in &block.instructions {
                match inst {
                    MirInst::Const { .. } => {}
                    MirInst::Unary { value, .. } => check_use(*value)?,
                    MirInst::Binary { left, right, .. } => {
                        check_use(*left)?;
                        check_use(*right)?;
                    }
                    MirInst::Call { args, .. } => {
                        for arg in args {
                            check_use(*arg)?;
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
                Terminator::RuntimeError { .. } => {}
            }
        }
    }
    Ok(())
}
