import Sang.Mir
import Init.Data.List.Perm
import Init.Data.UInt.Lemmas

namespace Sang
namespace Reduction

private theorem foldl_into (op : α → α → α) [Std.Associative op]
    (xs : List α) (seed prior : α) :
    xs.foldl op (op seed prior) = op seed (xs.foldl op prior) := by
  induction xs generalizing prior with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons, Std.Associative.assoc]
    exact ih _

/-- Combines contiguous chunks in order using only the monoid laws. -/
theorem fold_chunks (op : α → α → α) (unit : α) [Std.Associative op]
    [Std.LawfulIdentity op unit] (chunks : List (List α)) (seed : α) :
    (chunks.map (List.foldl op unit)).foldl op seed = chunks.flatten.foldl op seed := by
  induction chunks generalizing seed with
  | nil => rfl
  | cons chunk chunks ih =>
    simp only [List.map_cons, List.flatten_cons, List.foldl_cons, List.foldl_append, ih]
    rw [← foldl_into op chunk seed unit, Std.LawfulRightIdentity.right_id (op := op)]

/-- Covers strided lanes when their concatenation is a permutation of the input. -/
theorem fold_partition (op : α → α → α) (unit : α) [Std.Associative op]
    [Std.Commutative op] [Std.LawfulIdentity op unit] {chunks : List (List α)}
    {xs : List α} (partition : chunks.flatten.Perm xs) (seed : α) :
    (chunks.map (List.foldl op unit)).foldl op seed = xs.foldl op seed := by
  rw [fold_chunks]
  apply partition.foldl_eq' _ seed
  intro x _ y _ z
  rw [Std.Associative.assoc (op := op) z x y, Std.Associative.assoc (op := op) z y x,
    Std.Commutative.comm (op := op) x y]

theorem add_partition {chunks : List (List Word)} {xs : List Word}
    (partition : chunks.flatten.Perm xs) (seed : Word) :
    (chunks.map (List.foldl (· + ·) 0)).foldl (· + ·) seed = xs.foldl (· + ·) seed :=
  fold_partition (· + ·) 0 partition seed

theorem xor_partition {chunks : List (List Word)} {xs : List Word}
    (partition : chunks.flatten.Perm xs) (seed : Word) :
    (chunks.map (List.foldl (· ^^^ ·) 0)).foldl (· ^^^ ·) seed = xs.foldl (· ^^^ ·) seed :=
  fold_partition (· ^^^ ·) 0 partition seed

theorem and_partition {chunks : List (List Word)} {xs : List Word}
    (partition : chunks.flatten.Perm xs) (seed : Word) :
    (chunks.map (List.foldl (· &&& ·) (BitVec.allOnes 64))).foldl (· &&& ·) seed =
      xs.foldl (· &&& ·) seed :=
  fold_partition (· &&& ·) (BitVec.allOnes 64) partition seed

theorem or_partition {chunks : List (List Word)} {xs : List Word}
    (partition : chunks.flatten.Perm xs) (seed : Word) :
    (chunks.map (List.foldl (· ||| ·) 0)).foldl (· ||| ·) seed = xs.foldl (· ||| ·) seed :=
  fold_partition (· ||| ·) 0 partition seed

private def countBit (p : UInt8 → Bool) (byte : UInt8) : UInt8 := if p byte then 1 else 0

/-- Returns the number of matching bytes modulo 256. -/
def byteCount (p : UInt8 → Bool) (bytes : List UInt8) : UInt8 :=
  (bytes.map (countBit p)).foldl (· + ·) 0

theorem byte_count_partition (p : UInt8 → Bool) {chunks : List (List UInt8)}
    {bytes : List UInt8} (partition : chunks.flatten.Perm bytes) :
    (chunks.map (byteCount p)).foldl (· + ·) 0 = byteCount p bytes := by
  have mapped := partition.map (countBit p)
  rw [List.map_flatten] at mapped
  have folded := fold_partition (fun (x y : UInt8) ↦ x + y) 0 mapped 0
  rw [List.map_map] at folded
  exact folded

theorem byte_count_toNat (p : UInt8 → Bool) (bytes : List UInt8) :
    (byteCount p bytes).toNat = bytes.countP p % 256 := by
  induction bytes with
  | nil => rfl
  | cons byte rest ih =>
    have step : byteCount p (byte :: rest) = countBit p byte + byteCount p rest := by
      simp only [byteCount, List.map_cons, List.foldl_cons, UInt8.zero_add]
      rw [← foldl_into (fun (x y : UInt8) ↦ x + y) _ (countBit p byte) 0, UInt8.add_zero]
    rw [step, UInt8.toNat_add, ih, List.countP_cons]
    cases h : p byte <;> simp [countBit, h, Nat.add_comm, Nat.add_mod_mod]

theorem byte_count_exact_partition (p : UInt8 → Bool) {chunks : List (List UInt8)}
    {bytes : List UInt8} (partition : chunks.flatten.Perm bytes) :
    (chunks.map (List.countP p)).sum = bytes.countP p := by
  rw [← List.countP_flatten]
  exact partition.countP_eq p

end Reduction
end Sang
