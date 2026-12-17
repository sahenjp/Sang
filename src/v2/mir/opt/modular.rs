//! Compose short runs of state = (a(i) * state + b(i)) % m. Wrapping
//! arithmetic and signed remainder do not in general commute with reduction
//! modulo m. Prove each intermediate exact on a nonnegative interval and
//! keep the ordinary expanded operations for all seeds outside that interval.
use super::{BinOp, BlockId, HashMap, MirFunction, MirInst, Terminator, Type, ValueId};
use crate::v2::mir::LocalId;
use std::ops::Range;

// Four instructions for the seed test, six for the arithmetic and two stores.
pub(super) const COST: usize = 12;

#[derive(Clone, Copy)]
struct Linear {
    a: i64,
    b: i64,
}

impl Linear {
    const IDENTITY: Self = Self { a: 1, b: 0 };

    fn literal(b: i64) -> Option<Self> {
        (b >= 0).then_some(Self { a: 0, b })
    }

    fn binary(self, op: BinOp, rhs: Self) -> Option<Self> {
        let (a, b) = match op {
            BinOp::Add => (self.a.checked_add(rhs.a)?, self.b.checked_add(rhs.b)?),
            BinOp::Mul if rhs.a == 0 => (self.a.checked_mul(rhs.b)?, self.b.checked_mul(rhs.b)?),
            BinOp::Mul if self.a == 0 => return rhs.binary(op, self),
            _ => return None,
        };
        Some(Self { a, b })
    }

    // All coefficients are nonnegative. Bounding the sum also bounds its
    // product, including on the composed path.
    fn limit(self) -> i64 {
        (i64::MAX - self.b).checked_div(self.a).unwrap_or(i64::MAX)
    }
}

pub(super) struct Composition {
    state: LocalId,
    transform: Linear,
    modulus: i64,
    mask: i64,
}

pub(super) fn compose(
    core: &[MirInst],
    index: LocalId,
    trips: Range<i64>,
    constants: &HashMap<ValueId, i64>,
) -> Option<Composition> {
    let [expr @ .., MirInst::Binary {
        dst,
        op: BinOp::Rem,
        left,
        right,
    }, MirInst::LocalSet {
        local: state,
        value,
    }] = core
    else {
        return None;
    };
    let modulus = *constants.get(right)?;
    if value != dst || modulus < 2 || trips.end - trips.start < 3 {
        return None;
    }
    // A store alone can initialize a fresh local on each trip. That local
    // is not available for a seed read outside the body.
    if !expr
        .iter()
        .any(|inst| matches!(inst, MirInst::LocalGet { local, .. } if local == state))
    {
        return None;
    }
    let mut transform = Linear::IDENTITY;
    let mut limit = i64::MAX;
    let mut values = HashMap::new();
    for i in trips {
        values.clear();
        for inst in expr {
            let lookup = |v| {
                values
                    .get(&v)
                    .copied()
                    .or_else(|| Linear::literal(*constants.get(&v)?))
            };
            let form = match *inst {
                MirInst::Const { value, .. } => Linear::literal(value)?,
                MirInst::LocalGet { local, .. } if local == *state => Linear::IDENTITY,
                MirInst::LocalGet { local, .. } if local == index => Linear::literal(i)?,
                MirInst::Binary {
                    op, left, right, ..
                } => lookup(left)?.binary(op, lookup(right)?)?,
                _ => return None,
            };
            limit = limit.min(form.limit());
            values.insert(inst.destination()?, form);
        }
        let step = *values.get(left)?;
        // After every remainder, the next input and both coefficients
        // are in [0, m). This check also makes composition itself exact.
        if limit < modulus - 1 {
            return None;
        }
        transform = Linear {
            a: (step.a * transform.a) % modulus,
            b: (step.a * transform.b + step.b) % modulus,
        };
    }
    limit = limit.min(transform.limit());
    // The largest complete low-bit mask whose outputs fit the proof.
    // The same operation tests the sign and the upper bound of the seed.
    let mask = ((1u64 << (limit as u64 + 1).ilog2()) - 1) as i64;
    Some(Composition {
        state: *state,
        transform,
        modulus,
        mask,
    })
}

impl Composition {
    // Replace the old loop test with the composed path. The body still
    // contains the exact operations in source order for out-of-range seeds.
    pub(super) fn emit(
        self,
        f: &mut MirFunction,
        entry: BlockId,
        header: BlockId,
        body: BlockId,
        exit: BlockId,
    ) {
        let mut fresh = |ty| {
            let dst = f.values.len();
            f.values.push(ty);
            dst
        };
        let seed = fresh(Type::I64);
        let mask = fresh(Type::I64);
        let bounded = fresh(Type::I64);
        let condition = fresh(Type::Bool);
        f.blocks[entry].instructions.extend([
            MirInst::LocalGet {
                dst: seed,
                local: self.state,
            },
            MirInst::Const {
                dst: mask,
                value: self.mask,
            },
            MirInst::Binary {
                dst: bounded,
                op: BinOp::BitAnd,
                left: seed,
                right: mask,
            },
            MirInst::Binary {
                dst: condition,
                op: BinOp::Eq,
                left: bounded,
                right: seed,
            },
        ]);
        f.blocks[entry].terminator = Some(Terminator::Branch {
            condition,
            then_target: header,
            then_args: vec![],
            else_target: body,
            else_args: vec![],
        });
        let final_index = f.blocks[body].instructions.last().unwrap().clone();
        let block = &mut f.blocks[header];
        block.instructions.clear();
        let mut left = bounded;
        for (op, value) in [
            (BinOp::Mul, self.transform.a),
            (BinOp::Add, self.transform.b),
            (BinOp::Rem, self.modulus),
        ] {
            let right = fresh(Type::I64);
            let dst = fresh(Type::I64);
            block
                .instructions
                .push(MirInst::Const { dst: right, value });
            block.instructions.push(MirInst::Binary {
                dst,
                op,
                left,
                right,
            });
            left = dst;
        }
        block.instructions.push(MirInst::LocalSet {
            local: self.state,
            value: left,
        });
        block.instructions.push(final_index);
        block.terminator = Some(Terminator::Jump {
            target: exit,
            args: vec![],
        });
    }
}
