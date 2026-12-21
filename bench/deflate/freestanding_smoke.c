/* No-libc ELF proving inflate_avx2.o links and runs without a C runtime. */
#include "inflate_avx2.h"
#include "smoke_data.h"

__asm__(".globl _start\n"
        "_start:\n"
        "  xor %ebp, %ebp\n"
        "  and $-16, %rsp\n"
        "  call smoke_main\n"
        "  mov %eax, %edi\n"
        "  mov $231, %eax\n" /* exit_group */
        "  syscall\n");

static uint8_t g_out[sizeof k_orig + 64];

int smoke_main(void)
{
    size_t n = 0, i;
    if (sang_inflate_raw(k_comp, sizeof k_comp, g_out, sizeof k_orig, &n) != 0)
        return 1;
    if (n != sizeof k_orig)
        return 2;
    for (i = 0; i < n; i++)
        if (g_out[i] != k_orig[i])
            return 3;
    if (sang_inflate_raw(k_comp, sizeof k_comp, g_out, sizeof k_orig - 1, &n) != SANG_INFLATE_E_OVERFLOW)
        return 4;
    return 0;
}
