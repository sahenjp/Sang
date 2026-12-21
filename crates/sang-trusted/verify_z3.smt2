; Run z3 verify_z3.smt2. Every counterexample query must return unsat.
; Handwritten model for 64-bit usize. Wider intermediates specify exact arithmetic.
(set-logic QF_BV)
(define-sort Word () (_ BitVec 64))
(define-fun zero () Word (_ bv0 64))
(define-fun one () Word (_ bv1 64))
(define-fun eight () Word (_ bv8 64))
(define-fun signed-max () Word #x7fffffffffffffff)
(define-fun wide ((x Word)) (_ BitVec 128) ((_ zero_extend 64) x))
(declare-const x Word)
(declare-const y Word)

; For a power of two, ~mask is the last representable multiple.
(echo "align_up")
(define-fun mask () Word (bvsub y one))
(define-fun valid-align () Bool (and (distinct y zero) (= (bvand y mask) zero)))
(define-fun sum () Word (bvadd x mask))
(define-fun aligned () Word (bvand sum (bvnot mask)))
(define-fun align-ok () Bool (and valid-align (bvuge sum x)))
(push)
(assert (not (and
  (= align-ok (and valid-align (bvule x (bvnot mask))))
  (=> align-ok (and
    (= (wide sum) (bvadd (wide x) (wide mask)))
    (= (bvand aligned mask) zero)
    (bvuge aligned x)
    (bvult (bvsub aligned x) y))))))
(check-sat)
(pop)

; Test representability by a truncate and sign- or zero-extend round trip.
(declare-const bits (_ BitVec 8))
(define-fun n () Word ((_ zero_extend 56) bits))
(define-fun valid-width () Bool (and (bvuge n one) (bvule n (_ bv64 64))))
(define-fun shift () Word (bvsub (_ bv64 64) n))
(define-fun hi () Word (bvlshr signed-max shift))
(define-fun lo () Word (bvsub (bvneg hi) one))
(define-fun signed-fit () Bool (and valid-width (bvsle lo x) (bvsle x hi)))
(define-fun unsigned-fit () Bool (and valid-width (bvule x (bvlshr (bvnot zero) shift))))
(echo "fits_signed_bits")
(push)
(assert (not (and
  (=> valid-width (and
    (bvult shift (_ bv64 64))
    (= ((_ sign_extend 1) lo) (bvsub (bvneg ((_ zero_extend 1) hi)) (_ bv1 65)))))
  (= signed-fit (and valid-width (= x (bvashr (bvshl x shift) shift)))))))
(check-sat)
(pop)

(echo "fits_unsigned_bits")
(push)
(assert (distinct unsigned-fit (and valid-width (= x (bvlshr (bvshl x shift) shift)))))
(check-sat)
(pop)

(echo "patch_bounds_ok")
(declare-const width Word)
(define-fun patch-ok () Bool
  (and (bvule width eight) (bvule width x) (bvule y (bvsub x width))))
(push)
(assert (distinct patch-ok
  (and (bvule width eight) (bvule (bvadd (wide y) (wide width)) (wide x)))))
(check-sat)
(pop)

; checked_mul rejects a nonzero upper word of the exact product.
(echo "alloc_size_bytes")
(define-fun product () (_ BitVec 128) (bvmul (wide x) (wide y)))
(define-fun alloc-ok () Bool (and (bvsge x zero) (= ((_ extract 127 64) product) zero)))
(push)
(assert (not (and
  (= alloc-ok (and (bvule x signed-max) (bvule product (wide (bvnot zero)))))
  (=> alloc-ok (= (wide (bvmul x y)) product)))))
(check-sat)
(pop)

; src/v2/buffer.rs:16,44 reserve one length word and double before clamping.
(echo "buffer capacity")
(define-fun limit () Word (bvsub (bvlshr signed-max (_ bv3 64)) one))
(push)
(assert (distinct (bvule x limit)
  (bvule (bvmul (bvadd (wide x) (wide one)) (wide eight)) (wide signed-max))))
(check-sat)
(pop)
(echo "buffer growth")
(push)
(assert (and (bvult x limit) (bvugt (bvadd (wide x) (wide x)) (wide signed-max))))
(check-sat)
(pop)

(echo "slab_class_for")
(define-fun class () Word
  (ite (bvule x (_ bv32 64)) zero
  (ite (bvule x (_ bv64 64)) one
  (ite (bvule x (_ bv128 64)) (_ bv2 64)
  (ite (bvule x (_ bv256 64)) (_ bv3 64)
  (ite (bvule x (_ bv512 64)) (_ bv4 64)
  (ite (bvule x (_ bv1024 64)) (_ bv5 64)
  (ite (bvule x (_ bv2048 64)) (_ bv6 64) (_ bv7 64)))))))))
(define-fun slab-ok () Bool (distinct class (_ bv7 64)))
(define-fun cap () Word (bvshl (_ bv32 64) class))
(push)
(assert (not (and
  (= slab-ok (bvule x (_ bv2048 64)))
  (=> slab-ok (and
    (bvult class (_ bv7 64))
    (bvuge cap x)
    (bvule cap (_ bv2048 64))
    (or (= class zero) (bvugt x (bvlshr cap one)))
    (bvule (bvadd (wide cap) (_ bv16 128)) (_ bv65536 128)))))))
(check-sat)
(pop)
