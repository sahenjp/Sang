//! Shared by the JIT and the freestanding runtime. CPUID never faults on any
//! x86_64 CPU, so this probe is safe to call before dispatching to AVX2/BMI2
//! kernels; it never emits AVX2 instructions itself.

/// Returns whether the CPU and OS both enable AVX2 and BMI2.
#[cfg(target_arch = "x86_64")]
pub fn has_avx2_bmi2() -> bool {
    use core::arch::x86_64::__cpuid_count;
    let max_leaf = __cpuid_count(0, 0).eax;
    if max_leaf < 7 {
        return false;
    }
    // XGETBV is only defined once OSXSAVE is set; without XMM/YMM state in
    // XCR0, AVX2 instructions would fault, so report false.
    const OSXSAVE: u32 = 1 << 27;
    if __cpuid_count(1, 0).ecx & OSXSAVE == 0 {
        return false;
    }
    let lo: u32;
    let hi: u32;
    unsafe {
        core::arch::asm!(
            "xgetbv",
            in("ecx") 0u32,
            lateout("eax") lo,
            lateout("edx") hi,
            options(nomem, nostack, preserves_flags)
        );
    }
    if (u64::from(hi) << 32 | u64::from(lo)) & 0x6 != 0x6 {
        return false;
    }
    const AVX2: u32 = 1 << 5;
    const BMI2: u32 = 1 << 8;
    __cpuid_count(7, 0).ebx & (AVX2 | BMI2) == AVX2 | BMI2
}

/// Returns false on non-x86_64 targets; dispatch code must stay portable.
#[cfg(not(target_arch = "x86_64"))]
pub fn has_avx2_bmi2() -> bool {
    false
}

#[cfg(test)]
mod tests {
    #[test]
    fn avx2_bmi2_probe_is_stable_and_never_faults() {
        assert_eq!(super::has_avx2_bmi2(), super::has_avx2_bmi2());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_bmi2_probe_matches_raw_cpuid_leaf() {
        use core::arch::x86_64::__cpuid_count;
        let leaf7 = __cpuid_count(7, 0).ebx;
        const AVX2: u32 = 1 << 5;
        const BMI2: u32 = 1 << 8;
        let advertised = leaf7 & (AVX2 | BMI2) == AVX2 | BMI2;
        // The probe may only say yes when the leaf advertises both bits.
        assert!(super::has_avx2_bmi2() <= advertised);
    }
}
