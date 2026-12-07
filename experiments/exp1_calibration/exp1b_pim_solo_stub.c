#include <stdint.h>

/* Minimal guest stub to measure solo DDR DIMM-PIM Decode completion with zero host DRAM interference */
static inline void ace_m5_work_begin(uint64_t workid, uint64_t threadid) {
    register uint64_t rdi __asm__("rdi") = workid;
    register uint64_t rsi __asm__("rsi") = threadid;
    __asm__ __volatile__(".byte 0x0F, 0x04; .word 0x005a" : : "r"(rdi), "r"(rsi) : "memory");
}
static inline void ace_m5_work_end(uint64_t workid, uint64_t threadid) {
    register uint64_t rdi __asm__("rdi") = workid;
    register uint64_t rsi __asm__("rsi") = threadid;
    __asm__ __volatile__(".byte 0x0F, 0x04; .word 0x005b" : : "r"(rdi), "r"(rsi) : "memory");
}

int main(void) {
    ace_m5_work_begin(0, 0);
    __asm__ __volatile__("nop" : : : "memory");
    ace_m5_work_end(0, 0);
    return 0;
}
