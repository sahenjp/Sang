import Sang.Mir

namespace Sang
namespace Affine

/-- Halves the even factor before multiplying modulo 2^64. -/
def triangular (n : Word) : Word :=
  let parity := n % 2
  ((n - parity) / 2) * ((n - 1) + parity)

private def triangularNat (n : Nat) : Nat := n * (n - 1) / 2

private theorem triangularNat_succ (n : Nat) :
    triangularNat (n + 1) = triangularNat n + n := by
  have h : (n + 1) * n = n * (n - 1) + 2 * n := by
    cases n with
    | zero => rfl
    | succ n =>
      simp only [Nat.add_sub_cancel, Nat.add_mul, Nat.mul_add, Nat.one_mul, Nat.mul_one]
      omega
  simpa only [triangularNat, Nat.add_sub_cancel] using
    congrArg (· / 2) h |>.trans (Nat.add_mul_div_left _ _ (by decide))

theorem triangular_eq_ofNat (n : Word) :
    triangular n = BitVec.ofNat 64 (n.toNat * (n.toNat - 1) / 2) := by
  by_cases hz : n = 0
  · subst n
    decide
  have hpos : 0 < n.toNat := by
    apply Nat.pos_of_ne_zero
    intro h
    exact hz (BitVec.eq_of_toNat_eq h)
  have hone : (1 : Word) ≤ n := by
    change 1 ≤ n.toNat
    exact hpos
  have hparity : (n % 2).toNat = n.toNat % 2 := BitVec.toNat_umod
  have hparityLe : n % 2 ≤ n := by
    rw [BitVec.le_def, hparity]
    exact Nat.mod_le _ _
  have half : ((n - n % 2) / 2).toNat = n.toNat / 2 := by
    rw [BitVec.toNat_udiv, BitVec.toNat_sub_of_le hparityLe, hparity]
    change (n.toNat - n.toNat % 2) / 2 = n.toNat / 2
    omega
  have previous : (n - 1).toNat = n.toNat - 1 := BitVec.toNat_sub_of_le hone
  by_cases he : n.toNat % 2 = 0
  · have hp : n % 2 = 0 := BitVec.eq_of_toNat_eq (hparity.trans he)
    have hd : 2 ∣ n.toNat := Nat.dvd_of_mod_eq_zero he
    apply BitVec.eq_of_toNat_eq
    have odd : n - 1 + 0 = n - 1 := BitVec.add_zero (n - 1)
    rw [triangular, BitVec.toNat_mul, half, hp, odd, previous, BitVec.toNat_ofNat,
      Nat.mul_div_right_comm hd]
  · have hpNat : n.toNat % 2 = 1 := by omega
    have hp : n % 2 = 1 := BitVec.eq_of_toNat_eq (hparity.trans hpNat)
    have hd : 2 ∣ n.toNat - 1 := Nat.dvd_of_mod_eq_zero (by omega)
    have hdiv : (n.toNat - 1) / 2 = n.toNat / 2 := by omega
    apply BitVec.eq_of_toNat_eq
    rw [triangular, BitVec.toNat_mul, half, hp, BitVec.sub_add_cancel, BitVec.toNat_ofNat,
      Nat.mul_comm n.toNat (n.toNat - 1), Nat.mul_div_right_comm hd, hdiv]

/-- Executes indices in ascending order without wrapping the trip count. -/
def run (acc a b : Word) : Nat → Word
  | 0 => acc
  | n + 1 => run acc a b n + a * BitVec.ofNat 64 n + b

private theorem run_closed_nat (acc a b : Word) (n : Nat) :
    run acc a b n = acc + a * BitVec.ofNat 64 (triangularNat n) + b * BitVec.ofNat 64 n := by
  induction n with
  | zero =>
    simp [run, triangularNat, BitVec.mul_zero]
  | succ n ih =>
    rw [run, ih, triangularNat_succ, BitVec.ofNat_add, BitVec.ofNat_add,
      BitVec.mul_add, BitVec.mul_add, BitVec.mul_one]
    ac_rfl

theorem closed_form (acc a b n : Word) :
    run acc a b n.toNat = acc + a * triangular n + b * n := by
  rw [run_closed_nat, triangular_eq_ofNat, BitVec.ofNat_toNat]
  rfl

theorem add_zero (x : Word) : BinOp.eval .add x 0 = .ok x := by
  simp [BinOp.eval, BinOp.checked, BinOp.value]

theorem sub_zero (x : Word) : BinOp.eval .sub x 0 = .ok x := by
  simp [BinOp.eval, BinOp.checked, BinOp.value]

theorem mul_zero (x : Word) : BinOp.eval .mul x 0 = .ok 0 := by
  simp [BinOp.eval, BinOp.checked, BinOp.value, BitVec.mul_zero]

theorem mul_one (x : Word) : BinOp.eval .mul x 1 = .ok x := by
  simp [BinOp.eval, BinOp.checked, BinOp.value]

theorem sdiv_one (x : Word) : BinOp.eval .sdiv x 1 = .ok x := by
  have nonzero : (1 : Word) ≠ 0 := by decide
  have notNegOne : (1 : Word) ≠ -1 := by decide
  simp only [BinOp.eval, BinOp.checked, ite_true, ite_eq_right nonzero,
    notNegOne, and_false, ite_false, BinOp.value]
  exact congrArg EvalResult.ok (BitVec.sdiv_one (x := x))

theorem bitwise_identities (x : Word) :
    BinOp.eval .bitAnd x 0 = .ok 0 ∧ BinOp.eval .bitAnd x (-1) = .ok x ∧
    BinOp.eval .bitAnd x x = .ok x ∧ BinOp.eval .bitOr x 0 = .ok x ∧
    BinOp.eval .bitOr x (-1) = .ok (-1) ∧ BinOp.eval .bitOr x x = .ok x ∧
    BinOp.eval .bitXor x 0 = .ok x ∧ BinOp.eval .bitXor x x = .ok 0 := by
  simp [BinOp.eval, BinOp.checked, BinOp.value, BitVec.neg_one_eq_allOnes]
  exact ⟨BitVec.and_allOnes, BitVec.or_allOnes⟩

theorem branchless_bool_word (c : Bool) :
    (if c then (1 : Word) else 0) = boolWord c := by
  cases c <;> rfl

private theorem safe_of_positive_divisor (op : BinOp) (x y : Word)
    (nonzero : y ≠ 0) (nonnegative : y.msb = false) : op.safe x y := by
  intro _
  refine ⟨nonzero, ?_⟩
  intro ⟨_, he⟩
  have negOneMsb : (-1 : Word).msb = true := by decide
  rw [he, negOneMsb] at nonnegative
  contradiction

/-- On nonnegative inputs, signed division by a positive power of two is a shift. -/
theorem sdiv_pow2_of_nonnegative (x : Word) (k : Nat) (hx : x.msb = false) (hk : k < 63) :
    BinOp.eval .sdiv x (.ofNat 64 (2 ^ k)) = .ok (x.sshiftRight k) := by
  let divisor := BitVec.ofNat 64 (2 ^ k)
  have small : 2 ^ k < 2 ^ 63 := Nat.pow_lt_pow_of_lt (by decide) hk
  have divisorNat : divisor.toNat = 2 ^ k := by
    exact Nat.mod_eq_of_lt (Nat.lt_trans small (by decide))
  have divisorMsb : divisor.msb = false := by
    rw [BitVec.msb_eq_toNat, divisorNat]
    exact decide_eq_false (Nat.not_le_of_gt small)
  have nonzero : divisor ≠ 0 := by
    intro h
    rw [h] at divisorNat
    exact Nat.ne_of_gt (Nat.two_pow_pos k) divisorNat.symm
  rw [BinOp.eval_eq_ok_of_safe (safe_of_positive_divisor .sdiv x divisor nonzero divisorMsb)]
  apply congrArg EvalResult.ok
  change x.sdiv divisor = x.sshiftRight k
  rw [BitVec.sdiv_eq, hx, divisorMsb, BitVec.sshiftRight_eq_of_msb_false hx]
  apply BitVec.eq_of_toNat_eq
  change (x / divisor).toNat = (x >>> k).toNat
  rw [BitVec.toNat_udiv, divisorNat, BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow]

/-- Evaluates the division and remainder emitted on the positive path. -/
def triangularSigned (n : Word) : EvalResult Word :=
  (BinOp.eval .srem n 2).bind fun parity ↦
    (BinOp.eval .sdiv (n - parity) 2).bind fun half ↦
      .ok (half * ((n - 1) + parity))

theorem triangular_signed_eq (n : Word) (nonnegative : n.msb = false) :
    triangularSigned n = .ok (triangular n) := by
  have twoNonzero : (2 : Word) ≠ 0 := by decide
  have twoMsb : (2 : Word).msb = false := by decide
  have remEq : n.srem 2 = n % 2 := by rw [BitVec.srem_eq, nonnegative, twoMsb]
  have parityLe : n % 2 ≤ n := by
    rw [BitVec.le_def, BitVec.toNat_umod]
    exact Nat.mod_le _ _
  have evenMsb : (n - n % 2).msb = false := by
    have hn := BitVec.toNat_lt_of_msb_false nonnegative
    rw [BitVec.msb_eq_toNat, BitVec.toNat_sub_of_le parityLe]
    exact decide_eq_false (Nat.not_le_of_gt (Nat.lt_of_le_of_lt (Nat.sub_le ..) hn))
  have divEq : (n - n % 2).sdiv 2 = (n - n % 2) / 2 := by
    rw [BitVec.sdiv_eq, evenMsb, twoMsb]
    rfl
  unfold triangularSigned
  rw [BinOp.eval_eq_ok_of_safe (safe_of_positive_divisor .srem n 2 twoNonzero twoMsb)]
  simp only [EvalResult.bind, BinOp.value, remEq]
  rw [BinOp.eval_eq_ok_of_safe
    (safe_of_positive_divisor .sdiv (n - n % 2) 2 twoNonzero twoMsb)]
  simp only [BinOp.value, divEq, triangular]

def guardedClosedForm (acc a b bound : Word) : EvalResult Word :=
  if bound.toInt ≤ 0 then .ok acc
  else (triangularSigned bound).bind fun tri ↦ .ok (acc + a * tri + b * bound)

theorem signed_closed_form (acc a b bound : Word) :
    guardedClosedForm acc a b bound = .ok (run acc a b bound.toInt.toNat) := by
  unfold guardedClosedForm
  split
  next h =>
    rw [Int.toNat_eq_zero.mpr h]
    rfl
  next h =>
    have nonnegative : bound.msb = false := by
      rw [BitVec.msb_eq_toInt]
      exact decide_eq_false (by omega)
    rw [triangular_signed_eq bound nonnegative, BitVec.toNat_toInt_of_msb _ nonnegative,
      closed_form]
    rfl

end Affine
end Sang
