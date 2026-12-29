/* W3b host reference. An external, pre-project LIBXSMM ACE1 kernel for each
 * linear map, no ACE-Compiler projections and no PIM commands. Host vector
 * primitives are shared to keep the math and attention layout comparable.
 * This is a reconstruction, not a historical serving system. */
#define _GNU_SOURCE
#include <math.h>
#include <pthread.h>
#include <sys/mman.h>
#include "xsmm.h"
#include "ace/Runtime/ace_addressed_pim.h"

#define A64 _Alignas(64)
#define PLANE ((size_t)STRIDE*KV)
#define LAYER ((size_t)D*(2*D+2*KV+3*F))
#define WIN 15032385536ULL
/* Reproduce qwen7b_tp_driver.c's 64-byte-aligned slots before the first W. */
#define BATCH_Y ((size_t)B*HK*(G*STRIDE+G*DH))
#define FIRST (F*2 + F*4 + G*F*2 + BATCH_Y*4)
_Static_assert(BATCH_Y>=2u*B*F && (G*STRIDE)%16==0 && FIRST%64==0, "ring offset");
_Static_assert(FIRST+2*L*LAYER+4*B*L*PLANE<=WIN, "operand allocation");
_Static_assert(D%(NT*TILE)==0 && KV%(NT*TILE)==0 && F%(NT*TILE)==0, "shards");
_Static_assert(DEC_N>=B && DEC_N<=M, "physical Decode leading dimension");
static const unsigned pos[B]={1024,1536};
static const uint16_t *weights;
static uint16_t *hist;
static A64 uint16_t prefix[L-P0][2*PLANE];
static A64 float rms_weight[L][2][D], bias[L][D+2*KV];
static A64 float pre[2][M*D], dec[2][B*D], mid[M*D], tmp[M*D];
static A64 float q[M*D], k[M*KV], v[M*KV], gate[M*F], up[M*F], attf[M*D];
static A64 uint16_t x[M*D], packed[M*F+64], sw[M*F], attb[M*D];
static A64 float scores[NT][G*STRIDE], work[NT][STRIDE];
static A64 uint16_t query[NT][G*DH], prob[NT][G*STRIDE];
static unsigned appended[B][L], written[L-P0][M];
static unsigned parts[NT][2];
static unsigned n_d=L, n_p=L-P0;
static uint64_t start_tick, decode_ticks;

typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t cv;
    unsigned arrived, epoch;
} barrier_t;
#define INIT_BARRIER {PTHREAD_MUTEX_INITIALIZER,PTHREAD_COND_INITIALIZER,0,0}
static barrier_t team=INIT_BARRIER, all=INIT_BARRIER;

/* Sleeping team barrier. The ninth hardware context is the coordinator.
 * The ROI includes dispatch, synchronization and step transitions. */
static void meet(barrier_t *b,unsigned n) {
    pthread_mutex_lock(&b->mu);
    unsigned epoch=b->epoch;
    if(++b->arrived==n) {
        b->arrived=0;
        ++b->epoch;
        pthread_cond_broadcast(&b->cv);
    } else {
        while(epoch==b->epoch) pthread_cond_wait(&b->cv,&b->mu);
    }
    pthread_mutex_unlock(&b->mu);
}
static void sync_team(void) { meet(&team,NT); }

static __attribute__((noinline)) void prefault(void) {
    volatile unsigned char frame[256u*1024u];
    for(size_t i=0;i<sizeof(frame);i+=4096u) frame[i]=(unsigned char)(i>>12);
}
static uint16_t *cache(int p,unsigned layer,unsigned r) {
    return p ? prefix[layer-P0] : hist+((size_t)r*L+layer)*2*PLANE;
}
static void update(int p,unsigned l,unsigned r,unsigned rows) {
    unsigned at=p ? OFFSET+r : pos[r];
    unsigned iq=r*D, ik=r*KV;
    for(unsigned j=r;j<r+rows;++j) {
        ace_add_fp32_avx10(q+j*D,q+j*D,bias[l],D);
        ace_add_fp32_avx10(k+j*KV,k+j*KV,bias[l]+D,KV);
        ace_add_fp32_avx10(v+j*KV,v+j*KV,bias[l]+D+KV,KV);
    }
    ace_rope_inplace_fp32(q+iq,rows,H,DH,at,1000000.0f);
    ace_rope_inplace_fp32(k+ik,rows,HK,DH,at,1000000.0f);
    for(unsigned j=r;j<r+rows;++j) {
        unsigned dst=p ? OFFSET+j : pos[j];
        uint16_t *pk=cache(p,l,j);
        for(unsigned c=0;c<KV;c++) {
            size_t y=ace_panel32_index(STRIDE,dst,c);
            pk[y]=ace_fp32_to_bf16_rne(k[j*KV+c]);
            pk[PLANE+y]=ace_fp32_to_bf16_rne(v[j*KV+c]);
        }
        if(p) written[l-P0][j]=dst+1;
        else appended[j][l]=dst+1;
    }
}
static void attention(int p,unsigned l,unsigned t) {
    float scale=1.0f/sqrtf(DH);
    if(p) {
        int ids[M/NT];
        for(unsigned j=0;j<M/NT;j++) ids[j]=(int)(t*(M/NT)+j);
        const uint16_t *pk=cache(1,l,0);
        if(!ace_slice_causal_attn_avx10(q,pk,pk+PLANE,STRIDE,attf,attb,
                                       OFFSET,ids,M/NT,H,HK,DH,scale)) abort();
    } else {
        unsigned r=t/HK, col=(t%HK)*DH, n=pos[r]+1;
        unsigned off=r*D+col*G;
        const uint16_t *pk=cache(0,l,r);
        ace_fp32_to_bf16_avx10(q+off,query[t],G*DH);
        ace_cpu_batched_gqa_qk_avx10(G,query[t],pk,STRIDE,DH,n,col,scores[t]);
        for(unsigned g=0;g<G;g++)
            ace_decode_softmax_bf16_avx10(scores[t]+g*n,work[t],prob[t]+g*n,n,scale);
        ace_cpu_batched_gqa_pv_avx10(G,prob[t],pk+PLANE,STRIDE,n,DH,col,attf+off);
        ace_fp32_to_bf16_avx10(attf+off,attb+off,G*DH);
    }
}

static void run_layer(int p,unsigned l,unsigned t) {
    const unsigned rows=p ? M : B;
    const unsigned nr=p ? M/NT : (t<B);
    const unsigned r=p ? t*(M/NT) : t;
    const float *in=p ? pre[l&1] : dec[l&1];
    float *out=p ? pre[1-(l&1)] : dec[1-(l&1)];
    const uint16_t *w=weights+l*LAYER;
    if(nr) ace_rmsnorm_fp32_to_bf16_avx10(in+r*D,rms_weight[l][0],x+r*D,nr,D,1.0e-6f);
    sync_team();
    pack(packed,x,rows,D,t,NT);
    sync_team();
    linear(rows,D,D,w,packed,q,t,NT);  w+=(size_t)D*D;
    linear(rows,D,KV,w,packed,k,t,NT); w+=(size_t)D*KV;
    linear(rows,D,KV,w,packed,v,t,NT); w+=(size_t)D*KV;
    sync_team();
    if(nr) update(p,l,r,nr);
    sync_team();
    attention(p,l,t);
    sync_team();
    pack(packed,attb,rows,D,t,NT);
    sync_team();
    linear(rows,D,D,w,packed,tmp,t,NT); w+=(size_t)D*D;
    sync_team();
    if(nr) {
        ace_add_fp32_avx10(mid+r*D,in+r*D,tmp+r*D,nr*D);
        ace_rmsnorm_fp32_to_bf16_avx10(mid+r*D,rms_weight[l][1],x+r*D,nr,D,1.0e-6f);
    }
    sync_team();
    pack(packed,x,rows,D,t,NT);
    sync_team();
    linear(rows,D,F,w,packed,gate,t,NT); w+=(size_t)D*F;
    linear(rows,D,F,w,packed,up,t,NT);   w+=(size_t)D*F;
    sync_team();
    /* The MLP is elementwise. Split all real outputs evenly, also for B=2. */
    unsigned width=rows*F/NT, j=t*width;
    ace_swiglu_fp32_to_bf16_avx10(gate+j,up+j,sw+j,1,width);
    sync_team();
    pack(packed,sw,rows,F,t,NT);
    sync_team();
    linear(rows,F,D,w,packed,tmp,t,NT);
    sync_team();
    if(nr) ace_add_fp32_avx10(out+r*D,mid+r*D,tmp+r*D,nr*D);
    ++parts[t][p];
    sync_team();
}
static void *worker(void *arg) {
    unsigned t=(unsigned)(uintptr_t)arg;
    prefault();
    meet(&all,NT+1); /* ready, before WORKBEGIN */
    meet(&all,NT+1); /* release */
    for(unsigned l=0;l<n_d;l++) run_layer(0,l,t);
    if(!t) decode_ticks=ace_hw_cur_tick()-start_tick;
    sync_team();
    for(unsigned l=P0;l<P0+n_p;l++) run_layer(1,l,t);
    meet(&all,NT+1);
    meet(&all,NT+1); /* parked through WORKEND */
    return NULL;
}

static int verify(void) {
    for(unsigned t=0;t<NT;t++)
        if(parts[t][0]!=n_d || parts[t][1]!=n_p) return 0;
    for(unsigned j=0;j<B;j++) {
        for(unsigned l=0;l<n_d;l++)
            if(appended[j][l]!=pos[j]+1) return 0;
        for(unsigned c=0;c<D;c++)
            if(dec[n_d&1][j*D+c]!=(c ? 0.0f : 0.25f*(j+1))) return 0;
    }
    for(unsigned j=0;j<M;j++) {
        for(unsigned l=0;l<n_p;l++)
            if(written[l][j]!=OFFSET+j+1) return 0;
        for(unsigned c=0;c<D;c++)
            if(pre[(P0+n_p)&1][j*D+c]!=(c ? 0.0f : 0.25f)) return 0;
    }
    return 1;
}
int main(int argc,char **argv) {
    const char *wanted[]={"host08x","32","2","1536","128","8","1","fused","1",
                         "15032385536","52500","24","4","28","1024,1536"};
    if(argc!=16) return 2;
    for(int a=1;a<argc;a++) if(strcmp(argv[a],wanted[a-1])) return 2;
    unsigned char *data, *read_alias;
#ifdef ACE_GEM5_DOORBELL
    data=(void *)(uintptr_t)0x1000000000ULL;
    read_alias=(void *)(uintptr_t)0x3000000000ULL;
#else
    /* SDE validates a Decode and a Prefill layer. Zero-backed pages. SDE ticks are synthetic. */
    n_d=n_p=1;
    data=mmap(NULL,WIN,PROT_READ|PROT_WRITE,MAP_ANONYMOUS|MAP_PRIVATE|MAP_NORESERVE,-1,0);
    if(data==MAP_FAILED) return 3;
    read_alias=data;
#endif
    weights=(const uint16_t *)(read_alias+FIRST);
    hist=(uint16_t *)(data+FIRST+L*2*LAYER);
    for(int l=0;l<L;l++) for(int g=0;g<2;g++) for(int c=0;c<D;c++) rms_weight[l][g][c]=1.0f;
    for(int r=0;r<M;r++) pre[P0&1][r*D]=0.25f;
    for(int r=0;r<B;r++) dec[0][r*D]=0.25f*(r+1);
    pthread_t threads[NT];
    prefault();
    for(uintptr_t t=0;t<NT;t++) if(pthread_create(&threads[t],NULL,worker,(void *)t)) abort();
    meet(&all,NT+1);
    ace_m5_work_begin();
    start_tick=ace_hw_cur_tick();
    meet(&all,NT+1);
    meet(&all,NT+1);
    ace_m5_work_end();
    meet(&all,NT+1);
    for(unsigned t=0;t<NT;t++) if(pthread_join(threads[t],NULL)) abort();
    if(!verify()) return 4;
    printf("HOST_JSON {\"backend\":\"libxsmm-ace1\",\"mode\":\"decode_then_prefill\","
           "\"workers\":%d,\"coordinators\":1,\"m\":%d,\"b\":%d,\"s_kv\":1536,"
           "\"input_kv\":[1024,1536],\"pos_offset\":%d,\"p_begin\":%d,"
           "\"p_count\":%u,\"d_count\":%u,\"independent_decode_requests\":%d,"
           "\"dec_physical_rows\":%d,\"decode_end_ticks\":%llu,"
           "\"first_weight_byte\":%zu,\"weight_bytes\":%zu,"
           "\"p_appends\":%u,\"d_appends\":%u,\"checked_outputs\":%d,"
           "\"sink\":0.50,\"verified\":true}\n",
           NT,M,B,OFFSET,P0,n_p,n_d,B,DEC_N,(unsigned long long)decode_ticks,
           FIRST,2*L*LAYER,n_p*M,n_d*B,(M+B)*D);
    return 0;
}
