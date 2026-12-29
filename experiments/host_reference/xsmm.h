/* Same column-major LIBXSMM ACE1 export convention as calibration/projection.c. */
#pragma once
#include <libxsmm.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include "ace/Runtime/ace_hetero_runtime.h"
#include "libkernels.h"

enum { D=3584, F=18944, KV=512, DH=128, H=28, HK=4, G=7,
       M=32, B=2, P0=24, L=28, OFFSET=128, NT=8, TILE=64, STRIDE=1616 };

static inline void pack(uint16_t *out, const uint16_t *in, unsigned m, unsigned k,
                        unsigned tid, unsigned team) {
    const unsigned n = m==M ? M : DEC_N;
    for(unsigned i=tid*(k/team); i<(tid+1)*(k/team); i+=2) {
        uint16_t *pair=out+(size_t)i*n;
        if(n>m) memset(pair+2*m,0,(n-m)*4);
        for(unsigned r=0;r<m;r++)
            memcpy(pair+2*r,in+(size_t)r*k+i,4);
    }
}
static inline void linear(unsigned m, unsigned k, unsigned n, const uint16_t *w,
                          const uint16_t *packed, float *out, unsigned tid, unsigned team) {
    const unsigned nn=m==M ? M : DEC_N;
    const unsigned fn= (nn==M ? 4u : 0u) + (k==F ? 3u : n==KV ? 0u : n==D ? 1u : 2u);
    libxsmm_gemm_param p={0};
    p.b.primary=(void *)packed;
    for(unsigned col=tid*(n/team); col<(tid+1)*(n/team); col+=TILE) {
        p.a.primary=(void *)(w+(size_t)k*col);
        p.c.primary=out+col;
        lib_fns[fn](&p);
    }
}
