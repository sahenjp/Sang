use super::{BlockId, MirFunction, MirInst, MirProgram, Signatures, Terminator, ValueId};
use crate::v2::error::{Error, Result};
use crate::v2::hir::Type;
use std::collections::{BTreeSet, HashMap, VecDeque};

type AllocId = usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AllocState {
    Dead,
    Live,
    Conflict,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RefState {
    Never,
    Live(AllocId),
    Dead(AllocId),
    Conflict,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct OwnershipState {
    allocs: Vec<AllocState>,
    values: Vec<RefState>,
    locals: Vec<RefState>,
    initialized_aggregates: Vec<bool>,
}

struct Allocation {
    value: ValueId,
    parameter: bool,
}

struct Model {
    allocations: Vec<Allocation>,
    allocation_for_value: HashMap<ValueId, AllocId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Position {
    block: BlockId,
    order: usize,
}

fn error(message: impl Into<String>) -> Error {
    Error::new(message)
}

fn merge_alloc(left: AllocState, right: AllocState) -> AllocState {
    if left == right {
        left
    } else {
        AllocState::Conflict
    }
}

fn merge_ref(left: RefState, right: RefState) -> RefState {
    if left == right {
        left
    } else {
        RefState::Conflict
    }
}

fn merge_state(left: &mut OwnershipState, right: &OwnershipState) -> bool {
    let mut changed = false;
    for (current, incoming) in left.allocs.iter_mut().zip(&right.allocs) {
        let merged = merge_alloc(*current, *incoming);
        if *current != merged {
            *current = merged;
            changed = true;
        }
    }
    for (current, incoming) in left.values.iter_mut().zip(&right.values) {
        let merged = merge_ref(*current, *incoming);
        if *current != merged {
            *current = merged;
            changed = true;
        }
    }
    for (current, incoming) in left.locals.iter_mut().zip(&right.locals) {
        let merged = merge_ref(*current, *incoming);
        if *current != merged {
            *current = merged;
            changed = true;
        }
    }
    // A partial write is legal only after a whole value was stored on every path.
    for (current, incoming) in left
        .initialized_aggregates
        .iter_mut()
        .zip(&right.initialized_aggregates)
    {
        if *current && !incoming {
            *current = false;
            changed = true;
        }
    }
    changed
}

fn invalidate(state: &mut OwnershipState, allocation: AllocId) {
    state.allocs[allocation] = AllocState::Dead;
    for value in &mut state.values {
        if *value == RefState::Live(allocation) {
            *value = RefState::Dead(allocation);
        }
    }
    for local in &mut state.locals {
        if *local == RefState::Live(allocation) {
            *local = RefState::Dead(allocation);
        }
    }
}

/// A resize can move or shrink the payload, so views derived from the owner
/// die while the owner itself stays live.
fn invalidate_views(state: &mut OwnershipState, function: &MirFunction, allocation: AllocId) {
    for (id, value) in state.values.iter_mut().enumerate() {
        if *value == RefState::Live(allocation) && function.values[id].is_slice() {
            *value = RefState::Dead(allocation);
        }
    }
    for (id, local) in state.locals.iter_mut().enumerate() {
        if *local == RefState::Live(allocation) && function.locals[id].is_slice() {
            *local = RefState::Dead(allocation);
        }
    }
}

fn is_tracked(function: &MirFunction, value: ValueId) -> bool {
    value_type(function, value).is_some_and(|ty| ty.is_buffer() || ty.is_slice())
}

fn value_type(function: &MirFunction, value: ValueId) -> Option<Type> {
    function.values.get(value).copied()
}

fn ref_state(state: &OwnershipState, value: ValueId) -> RefState {
    state.values.get(value).copied().unwrap_or(RefState::Never)
}

fn live_ref_error(context: &str, state: RefState) -> Error {
    match state {
        RefState::Never => error(format!(
            "internal MIR owned buffer {context} before allocation"
        )),
        RefState::Dead(_) => error(format!(
            "internal MIR owned buffer {context} after free or move"
        )),
        RefState::Conflict => error(format!(
            "internal MIR owned buffer {context} has incompatible control-flow states"
        )),
        RefState::Live(_) => error(format!(
            "internal MIR owned buffer {context} uses inconsistent ownership state"
        )),
    }
}

fn live_ref(
    state: &OwnershipState,
    function: &MirFunction,
    value: ValueId,
    context: &str,
    validate: bool,
) -> Result<Option<AllocId>> {
    let Some(ty) = value_type(function, value) else {
        return Ok(None);
    };
    if ty.is_slice() {
        // Parameter slices and string views have no tracked owner (`Never`).
        let stale = match ref_state(state, value) {
            RefState::Dead(_) | RefState::Conflict => true,
            RefState::Live(allocation) => state.allocs.get(allocation) != Some(&AllocState::Live),
            RefState::Never => false,
        };
        if validate && stale {
            return Err(error(format!(
                "borrowed view {context} after its owner was resized, freed or moved"
            )));
        }
        return Ok(None);
    }
    if !ty.is_buffer() {
        return Ok(None);
    }
    let reference = ref_state(state, value);
    if let RefState::Live(allocation) = reference {
        if state.allocs.get(allocation) == Some(&AllocState::Live) {
            return Ok(Some(allocation));
        }
    }
    if validate {
        Err(live_ref_error(context, reference))
    } else {
        Ok(None)
    }
}

fn move_or_free(state: &mut OwnershipState, allocation: AllocId) {
    invalidate(state, allocation);
}

fn transfer_inst(
    state: &mut OwnershipState,
    function: &MirFunction,
    model: &Model,
    signatures: &Signatures<'_>,
    inst: &MirInst,
    validate: bool,
) -> Result<()> {
    match inst {
        MirInst::BufferAlloc { dst, .. } => {
            if let Some(&allocation) = model.allocation_for_value.get(dst) {
                match state.allocs.get(allocation) {
                    Some(AllocState::Dead) => {
                        state.allocs[allocation] = AllocState::Live;
                    }
                    Some(AllocState::Live) => {
                        state.allocs[allocation] = AllocState::Conflict;
                        if validate {
                            return Err(error(
                                "internal MIR buffer allocation while a previous owner is live",
                            ));
                        }
                    }
                    Some(AllocState::Conflict) => {
                        if validate {
                            return Err(error(
                                "internal MIR buffer allocation has incompatible control-flow states",
                            ));
                        }
                    }
                    None => {
                        if validate {
                            return Err(error("internal MIR buffer allocation state is missing"));
                        }
                    }
                }
                if *dst < state.values.len() {
                    state.values[*dst] = RefState::Live(allocation);
                }
            }
        }
        MirInst::FieldSet { local, .. } | MirInst::LocalGet { local, .. }
            if function.locals[*local].is_aggregate() =>
        {
            if validate && !state.initialized_aggregates[*local] {
                let kind = if matches!(function.locals[*local], Type::Enum(_)) {
                    "enum"
                } else {
                    "struct"
                };
                return Err(error(format!(
                    "internal MIR access to uninitialized {kind} local"
                )));
            }
        }
        MirInst::BytesOf { dst, .. } => {
            // Literals and runtime strings outlive every frame-local view.
            if *dst < state.values.len() {
                state.values[*dst] = RefState::Never;
            }
        }
        MirInst::Subslice { dst, buffer, .. } => {
            live_ref(state, function, *buffer, "slice base use", validate)?;
            let reference = ref_state(state, *buffer);
            if *dst < state.values.len() {
                state.values[*dst] = reference;
            }
        }
        MirInst::LocalGet { dst, local } => {
            if is_tracked(function, *dst) {
                let reference = state.locals.get(*local).copied().unwrap_or(RefState::Never);
                if *dst < state.values.len() {
                    state.values[*dst] = reference;
                }
            }
        }
        MirInst::LocalSet { local, value } => {
            if function.locals[*local].is_aggregate() {
                state.initialized_aggregates[*local] = true;
            } else if is_tracked(function, *value) {
                live_ref(state, function, *value, "local store", validate)?;
                let incoming = ref_state(state, *value);
                if let Some(old) = state.locals.get(*local).copied() {
                    if let (RefState::Live(old_alloc), RefState::Live(new_alloc)) = (old, incoming)
                    {
                        if function.locals[*local].is_buffer()
                            && old_alloc != new_alloc
                            && state.allocs.get(old_alloc) == Some(&AllocState::Live)
                            && validate
                        {
                            return Err(error(
                                "internal MIR local overwrite would lose a live owned buffer",
                            ));
                        }
                    }
                }
                if *local < state.locals.len() {
                    state.locals[*local] = incoming;
                }
            }
        }
        MirInst::BufferLen { buffer, .. } => {
            live_ref(state, function, *buffer, "len use", validate)?;
        }
        MirInst::BufferLoad { buffer, .. } => {
            live_ref(state, function, *buffer, "load use", validate)?;
        }
        MirInst::BufferStore { buffer, .. } => {
            live_ref(state, function, *buffer, "store use", validate)?;
        }
        MirInst::BufferFree { buffer } => {
            if value_type(function, *buffer).is_some_and(Type::is_slice) {
                if validate {
                    return Err(error("internal MIR free of a borrowed slice"));
                }
                return Ok(());
            }
            if value_type(function, *buffer).is_some_and(Type::is_buffer) {
                let reference = ref_state(state, *buffer);
                let allocation = match reference {
                    RefState::Live(allocation)
                        if state.allocs.get(allocation) == Some(&AllocState::Live) =>
                    {
                        allocation
                    }
                    RefState::Never => {
                        if validate {
                            return Err(error("internal MIR free before buffer allocation"));
                        }
                        return Ok(());
                    }
                    RefState::Dead(_) => {
                        if validate {
                            return Err(error(
                                "internal MIR double free or free after ownership move",
                            ));
                        }
                        return Ok(());
                    }
                    RefState::Conflict => {
                        if validate {
                            return Err(error(
                                "internal MIR free has incompatible control-flow states",
                            ));
                        }
                        return Ok(());
                    }
                    RefState::Live(_) => {
                        if validate {
                            return Err(error(
                                "internal MIR free uses inconsistent ownership state",
                            ));
                        }
                        return Ok(());
                    }
                };
                move_or_free(state, allocation);
            }
        }
        MirInst::CallIndirect { args, .. } => {
            // Function types can borrow a buffer as a slice, never take ownership.
            for arg in args {
                live_ref(
                    state,
                    function,
                    *arg,
                    "borrowed call argument use",
                    validate,
                )?;
            }
        }
        MirInst::Call {
            function: callee,
            args,
            ..
        } => {
            let signature = signatures
                .get(callee.as_str())
                .ok_or_else(|| error("internal MIR call to missing function"))?;
            let mut borrowed = Vec::new();
            let mut moved = Vec::new();
            let mut resized = Vec::new();
            let mutator = super::super::hir::buffer_mutator(callee);
            for (arg, expected) in args.iter().zip(&signature.params) {
                if value_type(function, *arg).is_some_and(Type::is_slice) {
                    live_ref(state, function, *arg, "borrowed call argument use", validate)?;
                    continue;
                }
                if !value_type(function, *arg).is_some_and(Type::is_buffer) {
                    continue;
                }
                // A resizing intrinsic needs a live mutable owner, but keeps
                // its descriptor in the caller and never takes ownership.
                let borrow = expected.is_slice() || mutator;
                let context = if borrow {
                    "borrowed call argument use"
                } else {
                    "owned call argument use"
                };
                if let Some(allocation) = live_ref(state, function, *arg, context, validate)? {
                    if borrow {
                        borrowed.push(allocation);
                        if mutator {
                            resized.push(allocation);
                        }
                    } else if expected.is_buffer() {
                        moved.push(allocation);
                    }
                }
            }
            if validate {
                if moved.iter().any(|allocation| borrowed.contains(allocation)) {
                    return Err(error(
                        "internal MIR owned buffer move aliases a borrowed call argument",
                    ));
                }
                if moved
                    .iter()
                    .enumerate()
                    .any(|(index, allocation)| moved[..index].contains(allocation))
                {
                    return Err(error(
                        "internal MIR owned buffer moved more than once by one call",
                    ));
                }
            }
            for allocation in resized {
                invalidate_views(state, function, allocation);
            }
            let mut moved_once = Vec::new();
            for allocation in moved {
                if !moved_once.contains(&allocation) {
                    moved_once.push(allocation);
                    move_or_free(state, allocation);
                }
            }
        }
        // Layouts contain only plain values. Copies and field writes cannot
        // transfer a buffer owner or extend a borrow.
        MirInst::Struct { .. }
        | MirInst::Variant { .. }
        | MirInst::Tag { .. }
        | MirInst::Payload { .. }
        | MirInst::FieldGet { .. }
        | MirInst::FieldSet { .. }
        | MirInst::Const { .. }
        | MirInst::FloatConst { .. }
        | MirInst::FuncAddr { .. }
        | MirInst::CStr { .. }
        | MirInst::Unary { .. }
        | MirInst::Binary { .. }
        | MirInst::ReadByte { .. }
        | MirInst::WriteByte { .. }
        | MirInst::Arg { .. }
        | MirInst::EffectFind { .. }
        | MirInst::EffectPending { .. }
        | MirInst::EffectAbort { .. }
        | MirInst::EffectTake { .. }
        | MirInst::EffectDispatch { .. }
        | MirInst::HandlerEnter { .. }
        | MirInst::HandlerExit { .. }
        | MirInst::FrameLoad { .. }
        | MirInst::FrameStore { .. } => {}
    }
    Ok(())
}

fn terminator_edges(terminator: &Terminator) -> Vec<(BlockId, &[ValueId])> {
    match terminator {
        Terminator::Jump { target, args } => vec![(*target, args)],
        Terminator::Branch {
            then_target,
            then_args,
            else_target,
            else_args,
            ..
        } => vec![(*then_target, then_args), (*else_target, else_args)],
        Terminator::Return { .. } | Terminator::RuntimeError { .. } | Terminator::Propagate => {
            Vec::new()
        }
    }
}

fn apply_edge_args(
    state: &OwnershipState,
    function: &MirFunction,
    target: BlockId,
    args: &[ValueId],
) -> OwnershipState {
    let mut edge = state.clone();
    let Some(target_block) = function.blocks.get(target) else {
        return edge;
    };
    for (param, arg) in target_block.params.iter().zip(args) {
        if is_tracked(function, *param) && *param < edge.values.len() {
            edge.values[*param] = if is_tracked(function, *arg) {
                ref_state(state, *arg)
            } else {
                RefState::Never
            };
        }
    }
    edge
}

fn build_model(function: &MirFunction) -> Model {
    let mut allocations = Vec::new();
    let mut allocation_for_value = HashMap::new();
    if let Some(entry) = function.blocks.first() {
        for value in &entry.params {
            if value_type(function, *value).is_some_and(Type::is_buffer) {
                allocation_for_value.insert(*value, allocations.len());
                allocations.push(Allocation {
                    value: *value,
                    parameter: true,
                });
            }
        }
    }
    for block in &function.blocks {
        for inst in &block.instructions {
            if let MirInst::BufferAlloc { dst, .. } = inst {
                allocation_for_value.insert(*dst, allocations.len());
                allocations.push(Allocation {
                    value: *dst,
                    parameter: false,
                });
            }
        }
    }
    Model {
        allocations,
        allocation_for_value,
    }
}

fn initial_state(function: &MirFunction, model: &Model) -> OwnershipState {
    let mut state = OwnershipState {
        allocs: vec![AllocState::Dead; model.allocations.len()],
        values: vec![RefState::Never; function.values.len()],
        locals: vec![RefState::Never; function.locals.len()],
        initialized_aggregates: vec![false; function.locals.len()],
    };
    for (allocation, allocation_model) in model.allocations.iter().enumerate() {
        if allocation_model.parameter {
            state.allocs[allocation] = AllocState::Live;
            if allocation_model.value < state.values.len() {
                state.values[allocation_model.value] = RefState::Live(allocation);
            }
        }
    }
    state
}

/// Blocks that an abandoning handler jumps to. They run after the resources of
/// the abandoned region were dropped on purpose, so they take the ownership
/// state the handler was entered with instead of the aborting block's state.
fn abort_targets(function: &MirFunction) -> Vec<bool> {
    let mut targets = vec![false; function.blocks.len()];
    for block in &function.blocks {
        for inst in &block.instructions {
            if let MirInst::HandlerEnter { unwind, .. } = inst {
                if *unwind < targets.len() {
                    targets[*unwind] = true;
                }
            }
        }
    }
    targets
}

fn analyze(
    function: &MirFunction,
    model: &Model,
    signatures: &Signatures<'_>,
) -> Result<Vec<Option<OwnershipState>>> {
    if function.blocks.is_empty() {
        return Err(error("internal MIR function without an entry block"));
    }
    let abandon = abort_targets(function);
    let mut inputs = vec![None; function.blocks.len()];
    inputs[0] = Some(initial_state(function, model));
    let mut worklist = VecDeque::from([0usize]);
    let mut queued = vec![false; function.blocks.len()];
    queued[0] = true;
    while let Some(block_index) = worklist.pop_front() {
        queued[block_index] = false;
        let Some(input) = inputs[block_index].clone() else {
            continue;
        };
        let block = &function.blocks[block_index];
        let mut state = input;
        for inst in &block.instructions {
            transfer_inst(&mut state, function, model, signatures, inst, false)?;
            if let MirInst::HandlerEnter { unwind, .. } = inst {
                // Everything allocated inside the body is abandoned, and
                // everything the caller owned is still owned here.
                let changed = match inputs.get_mut(*unwind).and_then(Option::as_mut) {
                    Some(current) => merge_state(current, &state),
                    None => {
                        if let Some(slot) = inputs.get_mut(*unwind) {
                            *slot = Some(state.clone());
                        }
                        true
                    }
                };
                if changed && !queued[*unwind] && *unwind < inputs.len() {
                    queued[*unwind] = true;
                    worklist.push_back(*unwind);
                }
            }
        }
        let Some(terminator) = &block.terminator else {
            continue;
        };
        for (target, args) in terminator_edges(terminator) {
            if target >= function.blocks.len() || abandon[target] {
                continue;
            }
            let edge = apply_edge_args(&state, function, target, args);
            let changed = match &mut inputs[target] {
                Some(current) => merge_state(current, &edge),
                None => {
                    inputs[target] = Some(edge);
                    true
                }
            };
            if changed && !queued[target] {
                queued[target] = true;
                worklist.push_back(target);
            }
        }
    }
    Ok(inputs)
}

fn cfg(function: &MirFunction) -> (Vec<bool>, Vec<Vec<BlockId>>) {
    let mut predecessors = vec![Vec::new(); function.blocks.len()];
    for (block_index, block) in function.blocks.iter().enumerate() {
        if let Some(terminator) = &block.terminator {
            for (target, _) in terminator_edges(terminator) {
                if target < function.blocks.len() {
                    predecessors[target].push(block_index);
                }
            }
        }
    }
    let mut reachable = vec![false; function.blocks.len()];
    if function.blocks.is_empty() {
        return (reachable, predecessors);
    }
    let mut queue = VecDeque::from([0usize]);
    reachable[0] = true;
    while let Some(block_index) = queue.pop_front() {
        let Some(block) = function.blocks.get(block_index) else {
            continue;
        };
        if let Some(terminator) = &block.terminator {
            for (target, _) in terminator_edges(terminator) {
                if target < function.blocks.len() && !reachable[target] {
                    reachable[target] = true;
                    queue.push_back(target);
                }
            }
        }
    }
    (reachable, predecessors)
}

fn dominators(function: &MirFunction) -> Vec<BTreeSet<BlockId>> {
    let (reachable, predecessors) = cfg(function);
    let reachable_blocks = reachable
        .iter()
        .enumerate()
        .filter_map(|(index, reachable)| reachable.then_some(index))
        .collect::<BTreeSet<_>>();
    let mut dominators = vec![BTreeSet::new(); function.blocks.len()];
    for block in 0..function.blocks.len() {
        if reachable[block] {
            dominators[block] = if block == 0 {
                BTreeSet::from([0])
            } else {
                reachable_blocks.clone()
            };
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for block in 1..function.blocks.len() {
            if !reachable[block] {
                continue;
            }
            let mut reachable_predecessors = predecessors[block]
                .iter()
                .copied()
                .filter(|predecessor| reachable[*predecessor]);
            let Some(first) = reachable_predecessors.next() else {
                continue;
            };
            let mut next = dominators[first].clone();
            for predecessor in reachable_predecessors {
                next = next
                    .intersection(&dominators[predecessor])
                    .copied()
                    .collect();
            }
            next.insert(block);
            if next != dominators[block] {
                dominators[block] = next;
                changed = true;
            }
        }
    }
    dominators
}

fn definition_positions(function: &MirFunction) -> HashMap<ValueId, Position> {
    let mut definitions = HashMap::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        for param in &block.params {
            definitions.insert(
                *param,
                Position {
                    block: block_index,
                    order: 0,
                },
            );
        }
        for (inst_index, inst) in block.instructions.iter().enumerate() {
            if let Some(dst) = inst.destination() {
                definitions.insert(
                    dst,
                    Position {
                        block: block_index,
                        order: inst_index + 1,
                    },
                );
            }
        }
    }
    definitions
}

fn note_use(
    function: &MirFunction,
    uses: &mut Vec<(ValueId, Position)>,
    value: ValueId,
    position: Position,
) {
    if matches!(
        value_type(function, value),
        Some(Type::Buffer(_) | Type::CStr | Type::Fn(_) | Type::Struct(_) | Type::Enum(_))
    ) {
        uses.push((value, position));
    }
}

fn verify_dominance(function: &MirFunction) -> Result<()> {
    let (reachable, _) = cfg(function);
    let dominators = dominators(function);
    let definitions = definition_positions(function);
    let mut uses = Vec::new();
    for (block_index, block) in function.blocks.iter().enumerate() {
        for (inst_index, inst) in block.instructions.iter().enumerate() {
            let position = Position {
                block: block_index,
                order: inst_index + 1,
            };
            match inst {
                MirInst::Struct { fields, .. } | MirInst::Variant { fields, .. } => {
                    for (_, value) in fields {
                        uses.push((*value, position));
                    }
                }
                MirInst::Tag { base, .. }
                | MirInst::Payload { base, .. }
                | MirInst::FieldGet { base, .. } => note_use(function, &mut uses, *base, position),
                MirInst::FieldSet { value, .. } => uses.push((*value, position)),
                MirInst::Unary { value, .. } => note_use(function, &mut uses, *value, position),
                MirInst::Binary { left, right, .. } => {
                    note_use(function, &mut uses, *left, position);
                    note_use(function, &mut uses, *right, position);
                }
                MirInst::Call { args, .. } | MirInst::CallIndirect { args, .. } => {
                    if let MirInst::CallIndirect { callee, .. } = inst {
                        note_use(function, &mut uses, *callee, position);
                    }
                    for arg in args {
                        note_use(function, &mut uses, *arg, position);
                    }
                }
                MirInst::LocalSet { value, .. } => note_use(function, &mut uses, *value, position),
                MirInst::BytesOf { string, .. } => note_use(function, &mut uses, *string, position),
                MirInst::Subslice { buffer, .. } => note_use(function, &mut uses, *buffer, position),
                MirInst::BufferLen { buffer, .. } => {
                    note_use(function, &mut uses, *buffer, position)
                }
                MirInst::BufferLoad { buffer, .. } => {
                    note_use(function, &mut uses, *buffer, position)
                }
                MirInst::BufferStore { buffer, .. } => {
                    note_use(function, &mut uses, *buffer, position)
                }
                MirInst::BufferFree { buffer } => note_use(function, &mut uses, *buffer, position),
                MirInst::Const { .. }
                | MirInst::FloatConst { .. }
                | MirInst::FuncAddr { .. }
                | MirInst::CStr { .. }
                | MirInst::LocalGet { .. }
                | MirInst::BufferAlloc { .. }
                | MirInst::ReadByte { .. }
                | MirInst::WriteByte { .. }
                | MirInst::Arg { .. }
                | MirInst::EffectFind { .. }
                | MirInst::EffectPending { .. }
                | MirInst::EffectAbort { .. }
                | MirInst::EffectTake { .. }
                | MirInst::EffectDispatch { .. }
                | MirInst::HandlerEnter { .. }
                | MirInst::HandlerExit { .. }
                | MirInst::FrameLoad { .. }
                | MirInst::FrameStore { .. } => {}
            }
        }
        if let Some(terminator) = &block.terminator {
            let position = Position {
                block: block_index,
                order: block.instructions.len() + 1,
            };
            match terminator {
                Terminator::Jump { args, .. } => {
                    for arg in args {
                        note_use(function, &mut uses, *arg, position);
                    }
                }
                Terminator::Branch {
                    condition,
                    then_args,
                    else_args,
                    ..
                } => {
                    note_use(function, &mut uses, *condition, position);
                    for arg in then_args.iter().chain(else_args) {
                        note_use(function, &mut uses, *arg, position);
                    }
                }
                Terminator::Return { value } => note_use(function, &mut uses, *value, position),
                Terminator::RuntimeError { .. } | Terminator::Propagate => {}
            }
        }
    }
    for (value, use_position) in uses {
        if !reachable[use_position.block] {
            continue;
        }
        let Some(definition) = definitions.get(&value) else {
            continue;
        };
        if !dominators[use_position.block].contains(&definition.block)
            || (definition.block == use_position.block && definition.order >= use_position.order)
        {
            let subject = match value_type(function, value) {
                Some(Type::Buffer(_)) => "owned buffer allocation or definition",
                Some(Type::CStr) => "cstr definition",
                Some(Type::Fn(_)) => "function pointer definition",
                Some(Type::Struct(_)) => "struct definition",
                Some(Type::Enum(_)) => "enum definition",
                _ => "field value definition",
            };
            return Err(error(format!(
                "internal MIR {subject} does not dominate use"
            )));
        }
    }
    Ok(())
}

fn validate_terminator(
    state: &mut OwnershipState,
    function: &MirFunction,
    model: &Model,
    terminator: &Terminator,
) -> Result<()> {
    match terminator {
        Terminator::Jump { args, .. } => {
            for arg in args {
                live_ref(state, function, *arg, "jump argument use", true)?;
            }
        }
        Terminator::Branch {
            then_args,
            else_args,
            ..
        } => {
            for arg in then_args.iter().chain(else_args) {
                live_ref(state, function, *arg, "branch argument use", true)?;
            }
        }
        Terminator::Return { .. } => {
            for (allocation, allocation_model) in model.allocations.iter().enumerate() {
                match state.allocs.get(allocation) {
                    Some(AllocState::Dead) => {}
                    Some(AllocState::Live) => {
                        return Err(error(format!(
                            "internal MIR owned buffer leaks on return (value {})",
                            allocation_model.value
                        )));
                    }
                    Some(AllocState::Conflict) => {
                        return Err(error(
                            "internal MIR owned buffer cleanup differs across control-flow paths",
                        ));
                    }
                    None => {
                        return Err(error("internal MIR ownership state is missing"));
                    }
                }
            }
        }
        // An aborting handler leaves the frame immediately, so buffers owned
        // by the abandoned scope stay allocated until the process exits.
        Terminator::Propagate => {}
        Terminator::RuntimeError { .. } => {}
    }
    Ok(())
}

fn validate_analysis(
    function: &MirFunction,
    model: &Model,
    signatures: &Signatures<'_>,
    inputs: &[Option<OwnershipState>],
) -> Result<()> {
    for (block_index, input) in inputs.iter().enumerate() {
        let Some(input) = input else {
            continue;
        };
        if input
            .allocs
            .iter()
            .any(|state| *state == AllocState::Conflict)
        {
            return Err(error(
                "internal MIR incompatible owned buffer states at control-flow join or loop backedge",
            ));
        }
        let mut state = input.clone();
        for inst in &function.blocks[block_index].instructions {
            transfer_inst(&mut state, function, model, signatures, inst, true)?;
        }
        if let Some(terminator) = &function.blocks[block_index].terminator {
            validate_terminator(&mut state, function, model, terminator)?;
        }
    }
    Ok(())
}

pub(super) fn verify_program(program: &MirProgram, signatures: &Signatures<'_>) -> Result<()> {
    for function in &program.functions {
        verify_dominance(function)?;
        let model = build_model(function);
        let inputs = analyze(function, &model, signatures)?;
        validate_analysis(function, &model, signatures, &inputs)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{build, validate, MirBlock, MirFunction, MirProgram};
    use super::*;
    use crate::v2::syntax::Elem;
    use crate::v2::{hir, jit, syntax};

    fn values(types: &[Type]) -> Vec<Type> {
        types.to_vec()
    }

    fn function(blocks: Vec<MirBlock>, values: Vec<Type>, locals: Vec<Type>) -> MirFunction {
        MirFunction {
            debug: None,
            name: "main".to_owned(),
            params: Vec::new(),
            return_type: Type::I64,
            values,
            locals,
            blocks,
        }
    }

    fn verify(function: MirFunction) -> Result<()> {
        validate(&MirProgram {
            effects: Vec::new(),
            externs: Default::default(),
            structs: Default::default(),
            functions: vec![function],
        })
    }

    fn const_block(instructions: Vec<MirInst>, terminator: Terminator) -> MirBlock {
        MirBlock {
            params: Vec::new(),
            instructions: instructions,
            terminator: Some(terminator),
        }
    }

    fn simple_alloc_program(after_free: Vec<MirInst>) -> MirFunction {
        let mut instructions = vec![
            MirInst::Const { dst: 0, value: 1 },
            MirInst::Const { dst: 1, value: 0 },
            MirInst::BufferAlloc {
                dst: 2,
                len: 0,
                fill: 1,
            },
            MirInst::BufferFree { buffer: 2 },
        ];
        let defines_result = after_free.iter().any(|inst| inst.destination() == Some(3));
        instructions.extend(after_free);
        if !defines_result {
            instructions.push(MirInst::Const { dst: 3, value: 0 });
        }
        function(
            vec![const_block(instructions, Terminator::Return { value: 3 })],
            values(&[Type::I64, Type::I64, Type::Buffer(Elem::I64), Type::I64]),
            Vec::new(),
        )
    }

    #[test]
    fn rejects_use_after_free() {
        let program = simple_alloc_program(vec![MirInst::BufferLen { dst: 3, buffer: 2 }]);
        let err = verify(program).unwrap_err();
        assert!(err.message.contains("after free"), "{}", err.message);
    }

    #[test]
    fn rejects_double_free() {
        let program = simple_alloc_program(vec![MirInst::BufferFree { buffer: 2 }]);
        let err = verify(program).unwrap_err();
        assert!(err.message.contains("double free"), "{}", err.message);
    }

    #[test]
    fn rejects_missing_cleanup_on_return() {
        let program = function(
            vec![const_block(
                vec![
                    MirInst::Const { dst: 0, value: 1 },
                    MirInst::Const { dst: 1, value: 0 },
                    MirInst::BufferAlloc {
                        dst: 2,
                        len: 0,
                        fill: 1,
                    },
                    MirInst::Const { dst: 3, value: 0 },
                ],
                Terminator::Return { value: 3 },
            )],
            values(&[Type::I64, Type::I64, Type::Buffer(Elem::I64), Type::I64]),
            Vec::new(),
        );
        let err = verify(program).unwrap_err();
        assert!(err.message.contains("leaks on return"), "{}", err.message);
    }

    #[test]
    fn rejects_free_of_borrowed_slice() {
        let mut program = function(
            vec![MirBlock {
                params: vec![0],
                instructions: vec![
                    MirInst::BufferFree { buffer: 0 },
                    MirInst::Const { dst: 1, value: 0 },
                ],
                terminator: Some(Terminator::Return { value: 1 }),
            }],
            values(&[Type::Slice(Elem::I64), Type::I64]),
            Vec::new(),
        );
        program.params = vec![Type::Slice(Elem::I64)];
        let err = verify(program).unwrap_err();
        assert!(err.message.contains("borrowed slice"), "{}", err.message);
    }

    #[test]
    fn rejects_incompatible_branch_cleanup() {
        let blocks = vec![
            const_block(
                vec![
                    MirInst::Const { dst: 0, value: 1 },
                    MirInst::Const { dst: 1, value: 0 },
                    MirInst::BufferAlloc {
                        dst: 2,
                        len: 0,
                        fill: 1,
                    },
                    MirInst::Const { dst: 3, value: 1 },
                ],
                Terminator::Branch {
                    condition: 3,
                    then_target: 1,
                    then_args: Vec::new(),
                    else_target: 2,
                    else_args: Vec::new(),
                },
            ),
            const_block(
                vec![MirInst::BufferFree { buffer: 2 }],
                Terminator::Jump {
                    target: 3,
                    args: Vec::new(),
                },
            ),
            const_block(
                Vec::new(),
                Terminator::Jump {
                    target: 3,
                    args: Vec::new(),
                },
            ),
            const_block(
                vec![MirInst::Const { dst: 4, value: 0 }],
                Terminator::Return { value: 4 },
            ),
        ];
        let program = function(
            blocks,
            values(&[Type::I64, Type::I64, Type::Buffer(Elem::I64), Type::Bool, Type::I64]),
            Vec::new(),
        );
        let err = verify(program).unwrap_err();
        assert!(
            err.message.contains("incompatible owned buffer states")
                || err.message.contains("cleanup differs"),
            "{}",
            err.message
        );
    }

    #[test]
    fn rejects_allocation_that_does_not_dominate_use() {
        let blocks = vec![const_block(
            vec![
                MirInst::BufferLen { dst: 0, buffer: 3 },
                MirInst::Const { dst: 1, value: 1 },
                MirInst::Const { dst: 2, value: 0 },
                MirInst::BufferAlloc {
                    dst: 3,
                    len: 1,
                    fill: 2,
                },
                MirInst::BufferFree { buffer: 3 },
            ],
            Terminator::Return { value: 0 },
        )];
        let program = function(
            blocks,
            values(&[Type::I64, Type::I64, Type::I64, Type::Buffer(Elem::I64)]),
            Vec::new(),
        );
        let err = verify(program).unwrap_err();
        assert!(err.message.contains("does not dominate"), "{}", err.message);
    }

    #[test]
    fn rejects_use_after_free_through_local_alias() {
        let program = function(
            vec![const_block(
                vec![
                    MirInst::Const { dst: 0, value: 1 },
                    MirInst::Const { dst: 1, value: 0 },
                    MirInst::BufferAlloc {
                        dst: 2,
                        len: 0,
                        fill: 1,
                    },
                    MirInst::LocalSet { local: 0, value: 2 },
                    MirInst::BufferFree { buffer: 2 },
                    MirInst::LocalGet { dst: 3, local: 0 },
                    MirInst::BufferLen { dst: 4, buffer: 3 },
                ],
                Terminator::Return { value: 4 },
            )],
            values(&[Type::I64, Type::I64, Type::Buffer(Elem::I64), Type::Buffer(Elem::I64), Type::I64]),
            vec![Type::Buffer(Elem::I64)],
        );
        let err = verify(program).unwrap_err();
        assert!(err.message.contains("after free"), "{}", err.message);
    }

    #[test]
    fn rejects_unfreed_allocation_at_loop_backedge() {
        let blocks = vec![
            const_block(
                vec![
                    MirInst::Const { dst: 0, value: 1 },
                    MirInst::Const { dst: 1, value: 0 },
                    MirInst::Const { dst: 3, value: 1 },
                ],
                Terminator::Jump {
                    target: 1,
                    args: Vec::new(),
                },
            ),
            const_block(
                Vec::new(),
                Terminator::Branch {
                    condition: 3,
                    then_target: 2,
                    then_args: Vec::new(),
                    else_target: 3,
                    else_args: Vec::new(),
                },
            ),
            const_block(
                vec![MirInst::BufferAlloc {
                    dst: 2,
                    len: 0,
                    fill: 1,
                }],
                Terminator::Jump {
                    target: 1,
                    args: Vec::new(),
                },
            ),
            const_block(
                vec![MirInst::Const { dst: 4, value: 0 }],
                Terminator::Return { value: 4 },
            ),
        ];
        let program = function(
            blocks,
            values(&[Type::I64, Type::I64, Type::Buffer(Elem::I64), Type::Bool, Type::I64]),
            Vec::new(),
        );
        let err = verify(program).unwrap_err();
        assert!(
            err.message.contains("loop backedge")
                || err.message.contains("incompatible control-flow states")
                || err.message.contains("previous owner is live"),
            "{}",
            err.message
        );
    }

    fn build_source(source: &str) -> MirProgram {
        let parsed = syntax::parse(source).unwrap();
        let hir = hir::lower(&parsed.program).unwrap();
        build(&hir).unwrap()
    }

    #[test]
    fn rejects_missing_cleanup_on_try_failure() {
        let mut mir = build_source(
            "enum Opt { Some(i64), None }
             fn read(x Opt) Opt {
                 let a = buffer(1, 2)
                 Opt::Some(a[0] + x?)
             }
             fn main() i64 { match read(Opt::None) { _ => 0 } }",
        );
        let read = mir.functions.iter_mut().find(|f| f.name == "read").unwrap();
        let failure = read
            .blocks
            .iter_mut()
            .find(|block| {
                block
                    .instructions
                    .iter()
                    .any(|inst| matches!(inst, MirInst::Variant { tag: 1, .. }))
            })
            .unwrap();
        failure
            .instructions
            .retain(|inst| !matches!(inst, MirInst::BufferFree { .. }));
        let err = validate(&mir).unwrap_err();
        assert!(err.message.contains("leaks on return"), "{err}");
    }

    #[test]
    fn extern_c_string_must_be_defined_before_the_call() {
        let mut mir = build_source(
            r#"extern "C" fn strlen(s cstr) i64
               fn main() i64 { strlen("abc") }"#,
        );
        mir.functions[0].blocks[0].instructions.swap(0, 1);
        let err = validate(&mir).unwrap_err();
        assert!(
            err.message
                .contains("cstr definition does not dominate use"),
            "{err}"
        );
    }

    #[test]
    fn enum_local_requires_initialization_in_every_match_arm() {
        let mut mir = build_source(
            "enum E { A, B }
             fn main() i64 {
                 mut e = E::A
                 match E::B { E::A => { e = E::B }, E::B => {} }
                 match e { E::A => 0, E::B => 1 }
             }",
        );
        mir.functions[0].blocks[0]
            .instructions
            .retain(|inst| !matches!(inst, MirInst::LocalSet { .. }));
        let err = validate(&mir).unwrap_err();
        assert!(err.message.contains("uninitialized enum local"), "{err}");
    }

    #[test]
    fn enum_payload_cannot_read_the_tag_or_another_variants_field() {
        let original = build_source(
            "enum E { A(i64), B }
             fn main() i64 { match E::A(3) { E::A(n) => n, E::B => 0 } }",
        );
        for (invalid_tag, invalid_offset) in [(0, 0), (1, 1)] {
            let mut mir = original.clone();
            for block in &mut mir.functions[0].blocks {
                for inst in &mut block.instructions {
                    if let MirInst::Payload { tag, offset, .. } = inst {
                        *tag = invalid_tag;
                        *offset = invalid_offset;
                    }
                }
            }
            let err = validate(&mir).unwrap_err();
            assert!(err.message.contains("invalid enum payload read"), "{err}");
        }
    }

    #[test]
    fn struct_local_requires_initialization_on_every_path() {
        for tail in ["p.x", "p.x = 4; p.x"] {
            let mut mir = build_source(&format!(
                "struct P {{ x i64 }} fn main() i64 {{
                    mut p = P {{ x: 1 }}
                    if arg(0) == 0 {{ p = P {{ x: 2 }} }} else {{}}
                    {tail}
                }}"
            ));
            mir.functions[0].blocks[0]
                .instructions
                .retain(|inst| !matches!(inst, MirInst::LocalSet { .. }));
            let err = validate(&mir).unwrap_err();
            assert!(err.message.contains("uninitialized struct local"), "{err}");
        }
    }

    #[test]
    fn scalar_constant_cannot_define_a_struct() {
        let mut mir = build_source("struct P { x i64 } fn main() i64 { P { x: 1 }.x }");
        let inst = &mut mir.functions[0].blocks[0].instructions[1];
        *inst = MirInst::Const {
            dst: inst.destination().unwrap(),
            value: 0,
        };
        assert!(validate(&mir)
            .unwrap_err()
            .message
            .contains("constant type"));
    }

    #[test]
    fn struct_definition_must_dominate_projection() {
        let mut mir = build_source("struct P { x i64 } fn main() i64 { P { x: 1 }.x }");
        let block = &mut mir.functions[0].blocks[0];
        block.instructions.swap(1, 2);
        let err = validate(&mir).unwrap_err();
        assert!(err.message.contains("struct definition does not dominate"));
    }

    #[test]
    fn struct_fields_cannot_hide_buffer_owners() {
        let mut mir = build_source(
            "struct P { x i64 } fn main() i64 { let b = buffer(1, 2); P { x: b[0] }.x }",
        );
        let block = &mut mir.functions[0].blocks[0];
        let owner = block
            .instructions
            .iter()
            .find_map(|inst| match inst {
                MirInst::BufferAlloc { dst, .. } => Some(*dst),
                _ => None,
            })
            .unwrap();
        for inst in &mut block.instructions {
            if let MirInst::Struct { fields, .. } = inst {
                fields[0].1 = owner;
            }
        }
        assert!(validate(&mir)
            .unwrap_err()
            .message
            .contains("invalid struct initializer"));
    }

    #[test]
    fn accepts_nested_loop_and_slice_real_program() {
        let mir = build_source(
            r#"fn read(a [i64]) i64 {
  a[0] + a[0] + len(a)
}
fn main() i64 {
  let n = 4;
  mut outer = buffer(n, 3);
  mut sum = 0;
  for i in 0..n {
    let inner = buffer(2, i);
    outer[i] = inner[1] + outer[i];
    sum = sum + read(outer);
  }
  sum
}
"#,
        );
        assert_eq!(jit::execute(&mir).unwrap(), 40);
    }

    #[test]
    fn accepts_nested_scopes_repeated_reads_and_trap_exit_paths() {
        let mir = build_source(
            r#"fn main() i64 {
  let a = buffer(3, 5);
  let x = if 1 < 2 {
    let b = buffer(2, 7);
    b[0] + b[1]
  } else {
    0
  };
  let q = 10 / 2;
  x + q + a[0] + a[1]
}
"#,
        );
        assert_eq!(jit::execute(&mir).unwrap(), 29);
    }
}
