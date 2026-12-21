import Sang.Mir

namespace Sang

/-- Generates a symbolic value and its safety condition over the input words. -/
def Expr.check (env : Env n) : Expr n → Word × Prop
  | .const value => (value, True)
  | .ref index => (env index, True)
  | .unary op arg =>
    let (x, safe) := arg.check env
    (op.eval x, safe)
  | .binary op left right =>
    let (x, leftSafe) := left.check env
    let (y, rightSafe) := right.check env
    (op.value x y, leftSafe ∧ rightSafe ∧ op.safe x y)
  | .ite cond yes no =>
    let (c, condSafe) := cond.check env
    let branch := if c = 0 then no.check env else yes.check env
    (branch.1, condSafe ∧ branch.2)

def Block.check : Block n → Env n → Word × Prop
  | .ret value, env => value.check env
  | .letVal value rest, env =>
    let (x, safe) := value.check env
    let (result, restSafe) := rest.check (env.push x)
    (result, safe ∧ restSafe)

def Expr.vc (expr : Expr n) (env : Env n) (post : Word → Prop) : Prop :=
  (expr.check env).2 ∧ post (expr.check env).1

def Block.vc (block : Block n) (env : Env n) (post : Word → Prop) : Prop :=
  (block.check env).2 ∧ post (block.check env).1

def Expr.depth : Expr n → Nat
  | .const _ | .ref _ => 1
  | .unary _ arg => arg.depth + 1
  | .binary _ left right => max left.depth right.depth + 1
  | .ite cond yes no => max cond.depth (max yes.depth no.depth) + 1

def Block.depth : Block n → Nat
  | .ret value => value.depth + 1
  | .letVal value rest => max value.depth rest.depth + 1

private inductive Valid (ready : Prop) (value : Word) : EvalResult Word → Prop where
  | ok : Valid ready value (.ok value)
  | fuelOut : ¬ ready → Valid ready value .fuelOut

private theorem Valid.weaken (valid : Valid ready value result) (h : other → ready) :
    Valid other value result := by
  cases valid with
  | ok => exact .ok
  | fuelOut insufficient => exact .fuelOut (insufficient ∘ h)

private theorem Valid.bind (valid : Valid ready value result)
    (nextValid : Valid ready out (next value)) :
    Valid ready out (result.bind next) := by
  cases valid with
  | ok => exact nextValid
  | fuelOut insufficient => exact .fuelOut insufficient

private theorem Expr.eval_valid (expr : Expr n) (env : Env n) (fuel : Nat)
    (safe : (expr.check env).2) :
    Valid (expr.depth ≤ fuel) (expr.check env).1 (expr.eval env fuel) := by
  induction expr generalizing fuel with
  | const value =>
    cases fuel with
    | zero => exact .fuelOut (by simp [Expr.depth])
    | succ fuel => exact .ok
  | ref index =>
    cases fuel with
    | zero => exact .fuelOut (by simp [Expr.depth])
    | succ fuel => exact .ok
  | unary op arg ih =>
    cases fuel with
    | zero => exact .fuelOut (by simp [Expr.depth])
    | succ fuel =>
      apply Valid.bind ((ih fuel safe).weaken ?_)
      · exact .ok
      · simp [Expr.depth]
  | binary op left right ihLeft ihRight =>
    cases fuel with
    | zero => exact .fuelOut (by simp [Expr.depth])
    | succ fuel =>
      change (left.check env).2 ∧ (right.check env).2 ∧
        op.safe (left.check env).1 (right.check env).1 at safe
      apply Valid.bind ((ihLeft fuel safe.1).weaken ?_)
      · apply Valid.bind ((ihRight fuel safe.2.1).weaken ?_)
        · rw [BinOp.eval_eq_ok_of_safe safe.2.2]
          exact .ok
        · simp [Expr.depth, Nat.max_le] <;> omega
      · simp [Expr.depth, Nat.max_le] <;> omega
  | ite cond yes no ihCond ihYes ihNo =>
    cases fuel with
    | zero => exact .fuelOut (by simp [Expr.depth])
    | succ fuel =>
      simp only [Expr.check] at safe ⊢
      apply Valid.bind ((ihCond fuel safe.1).weaken ?_)
      · by_cases h : (cond.check env).1 = 0
        · simp only [h, ite_true] at safe ⊢
          exact (ihNo fuel safe.2).weaken (by simp [Expr.depth, Nat.max_le] <;> omega)
        · simp only [h, ite_false] at safe ⊢
          exact (ihYes fuel safe.2).weaken (by simp [Expr.depth, Nat.max_le] <;> omega)
      · simp [Expr.depth, Nat.max_le] <;> omega

private theorem Block.eval_valid (block : Block n) (env : Env n) (fuel : Nat)
    (safe : (block.check env).2) :
    Valid (block.depth ≤ fuel) (block.check env).1 (block.eval env fuel) := by
  induction block generalizing fuel with
  | ret value =>
    cases fuel with
    | zero => exact .fuelOut (by simp [Block.depth])
    | succ fuel => exact (value.eval_valid env fuel safe).weaken (by simp [Block.depth])
  | letVal value rest ih =>
    cases fuel with
    | zero => exact .fuelOut (by simp [Block.depth])
    | succ fuel =>
      change (value.check env).2 ∧ (rest.check (env.push (value.check env).1)).2 at safe
      exact Valid.bind
        ((value.eval_valid env fuel safe.1).weaken (by simp [Block.depth, Nat.max_le] <;> omega))
        ((ih _ fuel safe.2).weaken (by simp [Block.depth, Nat.max_le] <;> omega))

/-- Excludes both division traps for any fuel and proves the returned postcondition. -/
theorem Expr.vc_sound (expr : Expr n) (env : Env n) (fuel : Nat) {post : Word → Prop}
    (h : expr.vc env post) :
    (∃ value, expr.eval env fuel = .ok value ∧ post value) ∨
      (expr.eval env fuel = .fuelOut ∧ fuel < expr.depth) := by
  have valid := expr.eval_valid env fuel h.1
  generalize expr.eval env fuel = result at valid ⊢
  cases valid with
  | ok => exact .inl ⟨_, rfl, h.2⟩
  | fuelOut insufficient => exact .inr ⟨rfl, Nat.lt_of_not_ge insufficient⟩

/-- Excludes both division traps for any fuel and proves the returned postcondition. -/
theorem Block.vc_sound (block : Block n) (env : Env n) (fuel : Nat) {post : Word → Prop}
    (h : block.vc env post) :
    (∃ value, block.eval env fuel = .ok value ∧ post value) ∨
      (block.eval env fuel = .fuelOut ∧ fuel < block.depth) := by
  have valid := block.eval_valid env fuel h.1
  generalize block.eval env fuel = result at valid ⊢
  cases valid with
  | ok => exact .inl ⟨_, rfl, h.2⟩
  | fuelOut insufficient => exact .inr ⟨rfl, Nat.lt_of_not_ge insufficient⟩

end Sang
