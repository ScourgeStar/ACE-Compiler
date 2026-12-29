/* All 8 unique GEMM shapes and all output shards on SDE. The short simulator
 * compatibility check uses one tile per row count, after successful SDE verification. */
#include "xsmm.h"
#include <math.h>
static _Alignas(64) uint16_t a[M * F], packed[M * F + 64];
static _Alignas(64) uint16_t weights[D * F];
static _Alignas(64) float dst[M * F + 64];

static int ax(int row, int p) { return (5*row + p*3 + 1) % 13 - 6; }
static int wx(int col, int p) { return (7*col + p*11 + 2) % 17 - 8; }

int main(void) {
    uint64_t outputs=0;
    ace_m5_work_begin();
    for(int index=0;index<8;index++) {
        const int rows=index<4 ? B : M;
        const int k=index%4==3 ? F : D;
        const int n=index%4==2 ? F : index%4==0 ? KV : D;
#ifdef ACE_GEM5_DOORBELL
        if (index!=0 && index!=4) continue;
        const int cols=TILE;
        const int team=n/TILE;
#else
        const int cols=n;
        const int team=NT;
#endif
#ifdef ACE_GEM5_DOORBELL
        for (int r=0;r<rows;r++) a[r*k+k-1]=ace_fp32_to_bf16_rne((float)(r+1));
        for (int j=0;j<cols;j++) weights[(k-2)*TILE+j*2+1]=ace_fp32_to_bf16_rne((float)(j+1));
#else
        for(int r=0;r<rows;r++) for(int j=0;j<k;j++)
            a[(size_t)r*k+j]=ace_fp32_to_bf16_rne(ax(r,j)/16.0f);
        for(int j=0;j<cols;j++) for(int p=0;p<k;p++)
            weights[(size_t)(j/TILE)*TILE*k+(size_t)(p/2)*2*TILE+(j%TILE)*2+(p&1)]
                =ace_fp32_to_bf16_rne(wx(j,p)/16.0f);
#endif
        for(unsigned t=0;t<NT;t++) pack(packed,a,rows,k,t,NT);
        memset(dst,0xff,sizeof(float)*n*(rows==M ? M : DEC_N));
        for(int t=0;t<cols/(n/team);t++) linear(rows,k,n,weights,packed,dst,t,team);
        /* These dyadic inputs make every product and sum exactly representable. */
#ifndef ACE_GEM5_DOORBELL
        float ref[13][17];
        for(int i=0;i<13;i++) for(int j=0;j<17;j++) {
            int sum=0;
            for(int p=0;p<k;p++) sum+=ax(i,p)*wx(j,p);
            ref[i][j]=sum/256.0f;
        }
#endif
        for(int i=0;i<rows;i++) for(int j=0;j<cols;j++) {
#ifdef ACE_GEM5_DOORBELL
            float expected=(float)((i+1)*(j+1));
#else
            float expected=ref[i%13][j%17];
#endif
            if(dst[(size_t)i*n+j]!=expected) {
                fprintf(stderr,"LIBXSMM failed shape %d at (%d,%d) %.8g vs %.8g\n",
                        index,i,j,dst[(size_t)i*n+j],expected);
                return 2;
            }
            outputs++;
        }
    }
    ace_m5_work_end();
    printf("XSMM_OK rows=%d outputs=%llu\n",DEC_N,(unsigned long long)outputs);
    return 0;
}
