import Sang.Affine
import Sang.Monoid
import Sang.VCGen
import Lean.Elab.Command

open Lean Elab Command

elab "#audit_axioms " decl:ident : command => do
  let axioms ← collectAxioms decl.getId
  for axiomName in axioms do
    unless #[`propext, `Classical.choice, `Quot.sound].contains axiomName do
      throwErrorAt decl "Unexpected axiom {axiomName}"
  elabCommand (← `(#print axioms $decl:ident))

#audit_axioms Sang.BinOp.eval_eq_ok_of_safe

#audit_axioms Sang.Affine.triangular_eq_ofNat
#audit_axioms Sang.Affine.closed_form
#audit_axioms Sang.Affine.signed_closed_form
#audit_axioms Sang.Affine.triangular_signed_eq
#audit_axioms Sang.Affine.add_zero
#audit_axioms Sang.Affine.sub_zero
#audit_axioms Sang.Affine.mul_zero
#audit_axioms Sang.Affine.mul_one
#audit_axioms Sang.Affine.sdiv_one
#audit_axioms Sang.Affine.bitwise_identities
#audit_axioms Sang.Affine.branchless_bool_word
#audit_axioms Sang.Affine.sdiv_pow2_of_nonnegative

#audit_axioms Sang.Reduction.fold_chunks
#audit_axioms Sang.Reduction.fold_partition
#audit_axioms Sang.Reduction.add_partition
#audit_axioms Sang.Reduction.xor_partition
#audit_axioms Sang.Reduction.and_partition
#audit_axioms Sang.Reduction.or_partition
#audit_axioms Sang.Reduction.byte_count_partition
#audit_axioms Sang.Reduction.byte_count_toNat
#audit_axioms Sang.Reduction.byte_count_exact_partition

#audit_axioms Sang.Expr.vc_sound
#audit_axioms Sang.Block.vc_sound
