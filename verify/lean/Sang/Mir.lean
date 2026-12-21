import Init.Data.BitVec

namespace Sang

abbrev Word := BitVec 64

inductive Trap where
  | divByZero
  | divOverflow
  deriving DecidableEq, Repr

inductive EvalResult (α : Type) where
  | ok (value : α)
  | trap (reason : Trap)
  | fuelOut
  deriving DecidableEq, Repr

def EvalResult.bind (result : EvalResult α) (next : α → EvalResult β) : EvalResult β :=
  match result with
  | .ok value => next value
  | .trap reason => .trap reason
  | .fuelOut => .fuelOut

def boolWord (value : Bool) : Word := (BitVec.ofBool value).zeroExtend 64

inductive UnOp where
  | neg
  deriving DecidableEq, Repr

def UnOp.eval : UnOp → Word → Word
  | .neg, x => -x

inductive BinOp where
  | add | sub | mul | bitAnd | bitOr | bitXor
  | eq | ne | slt | sle | sgt | sge | ult | ule | ugt | uge
  | sdiv | srem
  deriving DecidableEq, Repr

/-- Computes the raw result before applying Sang's division guards. -/
def BinOp.value : BinOp → Word → Word → Word
  | .add, x, y => x + y
  | .sub, x, y => x - y
  | .mul, x, y => x * y
  | .bitAnd, x, y => x &&& y
  | .bitOr, x, y => x ||| y
  | .bitXor, x, y => x ^^^ y
  | .eq, x, y => boolWord (x == y)
  | .ne, x, y => boolWord (x != y)
  | .slt, x, y => boolWord (x.slt y)
  | .sle, x, y => boolWord (x.sle y)
  | .sgt, x, y => boolWord (y.slt x)
  | .sge, x, y => boolWord (y.sle x)
  | .ult, x, y => boolWord (x.ult y)
  | .ule, x, y => boolWord (x.ule y)
  | .ugt, x, y => boolWord (y.ult x)
  | .uge, x, y => boolWord (y.ule x)
  | .sdiv, x, y => x.sdiv y
  | .srem, x, y => x.srem y

def BinOp.checked : BinOp → Bool
  | .sdiv | .srem => true
  | _ => false

def BinOp.eval (op : BinOp) (x y : Word) : EvalResult Word :=
  if op.checked then
    if y = 0 then .trap .divByZero
    else if x = BitVec.intMin 64 ∧ y = -1 then .trap .divOverflow
    else .ok (op.value x y)
  else .ok (op.value x y)

abbrev Env (n : Nat) := Fin n → Word

def Env.push (env : Env n) (value : Word) : Env (n + 1) :=
  Fin.cases value env

def BinOp.safe (op : BinOp) (x y : Word) : Prop :=
  op.checked = true → y ≠ 0 ∧ ¬ (x = BitVec.intMin 64 ∧ y = -1)

theorem BinOp.eval_eq_ok_of_safe {op : BinOp} {x y : Word} (h : op.safe x y) :
    op.eval x y = .ok (op.value x y) := by
  by_cases hc : op.checked = true
  · obtain ⟨nonzero, noOverflow⟩ := h hc
    simp only [BinOp.eval, hc, ite_true, ite_eq_right nonzero, ite_eq_right noOverflow]
  · simp [BinOp.eval, hc]

/-- Indices refer only to inputs and previously bound SSA values. -/
inductive Expr (n : Nat) where
  | const (value : Word)
  | ref (index : Fin n)
  | unary (op : UnOp) (arg : Expr n)
  | binary (op : BinOp) (left right : Expr n)
  | ite (cond yes no : Expr n)
  deriving Repr

/-- Each expression edge consumes one level of fuel. -/
def Expr.eval (env : Env n) : Nat → Expr n → EvalResult Word
  | 0, _ => .fuelOut
  | _ + 1, .const value => .ok value
  | _ + 1, .ref index => .ok (env index)
  | fuel + 1, .unary op arg =>
    (arg.eval env fuel).bind fun x ↦ .ok (op.eval x)
  | fuel + 1, .binary op left right =>
    (left.eval env fuel).bind fun x ↦
      (right.eval env fuel).bind fun y ↦ op.eval x y
  | fuel + 1, .ite cond yes no =>
    (cond.eval env fuel).bind fun c ↦
      if c = 0 then no.eval env fuel else yes.eval env fuel

/-- Extends the scope by one SSA value per binding. -/
inductive Block : Nat → Type where
  | ret (value : Expr n) : Block n
  | letVal (value : Expr n) (rest : Block (n + 1)) : Block n

def Block.eval : Block n → Env n → Nat → EvalResult Word
  | _, _, 0 => .fuelOut
  | .ret value, env, fuel + 1 => value.eval env fuel
  | .letVal value rest, env, fuel + 1 =>
    (value.eval env fuel).bind fun x ↦ rest.eval (env.push x) fuel

end Sang
