; Exp 1A: Dynamic M-Aware Multi-Tile ACE v1.15 BF16 Microkernels (T0..T7, zero tile spills)
;   1) ace_micro_1x8_bf16:         16x128 output block (M <= 16)
;   2) ace_micro_2x4_bf16:         32x64  output block (M = 17..32)
;   3) ace_micro_4x2_bf16:         64x32  output block (M >= 33)
;   4) ace_micro_4x2_bf16_kblk:    64x32  K-blocked accumulating block (acc_c=0 -> tilezero, acc_c=1 -> tilemovrowinsert)
;   5) ace_micro_4x2_bf16_kv_tcvt: 64x32  K-blocked + hardware-fused TCVTROWPS2BF16L/H + VPORD VNNI-2 PIM KV store
;                                         (zero FP32 store, zero scalar rounding loop, 128B contiguous per token-pair)

target triple = "x86_64-unknown-linux-gnu"

declare x86_amx @llvm.x86.acev1.tilezero.internal(i16, i16)
declare x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16, i16, x86_amx, <32 x bfloat>, <32 x bfloat>)
declare <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16, i16, x86_amx, i32)
declare x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16, i16, x86_amx, <16 x i32>, i32)
declare <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16l.internal(i16, i16, x86_amx, i32)
declare <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16h.internal(i16, i16, x86_amx, i32)

; ============================================================================
; 1x8 microkernel: C[16, 128] = A[16, 2*k_pairs] * W[128, 2*k_pairs]^T
; ============================================================================
define void @ace_micro_1x8_bf16(ptr noalias %a_packed,
                                ptr noalias %w_packed,
                                ptr noalias %c_out,
                                i64 %k_pairs,
                                i64 %ldc_elems) {
entry:
  %z0 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z1 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z2 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z3 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z4 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z5 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z6 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z7 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %has_k = icmp ugt i64 %k_pairs, 0
  br i1 %has_k, label %k_loop, label %store_init

k_loop:
  %kp = phi i64 [0, %entry], [%kp_next, %k_loop]
  %t0 = phi x86_amx [%z0, %entry], [%t0_next, %k_loop]
  %t1 = phi x86_amx [%z1, %entry], [%t1_next, %k_loop]
  %t2 = phi x86_amx [%z2, %entry], [%t2_next, %k_loop]
  %t3 = phi x86_amx [%z3, %entry], [%t3_next, %k_loop]
  %t4 = phi x86_amx [%z4, %entry], [%t4_next, %k_loop]
  %t5 = phi x86_amx [%z5, %entry], [%t5_next, %k_loop]
  %t6 = phi x86_amx [%z6, %entry], [%t6_next, %k_loop]
  %t7 = phi x86_amx [%z7, %entry], [%t7_next, %k_loop]

  %a0_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %kp
  %a0 = load <32 x bfloat>, ptr %a0_ptr, align 64

  %w_base = shl i64 %kp, 3
  %wi1 = or disjoint i64 %w_base, 1
  %wi2 = or disjoint i64 %w_base, 2
  %wi3 = or disjoint i64 %w_base, 3
  %wi4 = or disjoint i64 %w_base, 4
  %wi5 = or disjoint i64 %w_base, 5
  %wi6 = or disjoint i64 %w_base, 6
  %wi7 = or disjoint i64 %w_base, 7

  %w0_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %w_base
  %w1_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi1
  %w2_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi2
  %w3_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi3
  %w4_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi4
  %w5_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi5
  %w6_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi6
  %w7_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi7

  %w0 = load <32 x bfloat>, ptr %w0_ptr, align 64
  %w1 = load <32 x bfloat>, ptr %w1_ptr, align 64
  %w2 = load <32 x bfloat>, ptr %w2_ptr, align 64
  %w3 = load <32 x bfloat>, ptr %w3_ptr, align 64
  %w4 = load <32 x bfloat>, ptr %w4_ptr, align 64
  %w5 = load <32 x bfloat>, ptr %w5_ptr, align 64
  %w6 = load <32 x bfloat>, ptr %w6_ptr, align 64
  %w7 = load <32 x bfloat>, ptr %w7_ptr, align 64

  %t0_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t0, <32 x bfloat> %a0, <32 x bfloat> %w0)
  %t1_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t1, <32 x bfloat> %a0, <32 x bfloat> %w1)
  %t2_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t2, <32 x bfloat> %a0, <32 x bfloat> %w2)
  %t3_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t3, <32 x bfloat> %a0, <32 x bfloat> %w3)
  %t4_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t4, <32 x bfloat> %a0, <32 x bfloat> %w4)
  %t5_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t5, <32 x bfloat> %a0, <32 x bfloat> %w5)
  %t6_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t6, <32 x bfloat> %a0, <32 x bfloat> %w6)
  %t7_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t7, <32 x bfloat> %a0, <32 x bfloat> %w7)

  %kp_next = add nuw i64 %kp, 1
  %more_k = icmp ult i64 %kp_next, %k_pairs
  br i1 %more_k, label %k_loop, label %store_init

store_init:
  %f0 = phi x86_amx [%z0, %entry], [%t0_next, %k_loop]
  %f1 = phi x86_amx [%z1, %entry], [%t1_next, %k_loop]
  %f2 = phi x86_amx [%z2, %entry], [%t2_next, %k_loop]
  %f3 = phi x86_amx [%z3, %entry], [%t3_next, %k_loop]
  %f4 = phi x86_amx [%z4, %entry], [%t4_next, %k_loop]
  %f5 = phi x86_amx [%z5, %entry], [%t5_next, %k_loop]
  %f6 = phi x86_amx [%z6, %entry], [%t6_next, %k_loop]
  %f7 = phi x86_amx [%z7, %entry], [%t7_next, %k_loop]
  br label %row_store

row_store:
  %r = phi i64 [0, %store_init], [%r_next, %row_store]
  %r32 = trunc i64 %r to i32
  %row_off = mul i64 %r, %ldc_elems

  %v0 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f0, i32 %r32)
  %v1 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f1, i32 %r32)
  %v2 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f2, i32 %r32)
  %v3 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f3, i32 %r32)
  %v4 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f4, i32 %r32)
  %v5 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f5, i32 %r32)
  %v6 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f6, i32 %r32)
  %v7 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f7, i32 %r32)

  %c_row = getelementptr float, ptr %c_out, i64 %row_off
  %p1 = getelementptr float, ptr %c_row, i64 16
  %p2 = getelementptr float, ptr %c_row, i64 32
  %p3 = getelementptr float, ptr %c_row, i64 48
  %p4 = getelementptr float, ptr %c_row, i64 64
  %p5 = getelementptr float, ptr %c_row, i64 80
  %p6 = getelementptr float, ptr %c_row, i64 96
  %p7 = getelementptr float, ptr %c_row, i64 112

  store <16 x i32> %v0, ptr %c_row, align 64
  store <16 x i32> %v1, ptr %p1, align 64
  store <16 x i32> %v2, ptr %p2, align 64
  store <16 x i32> %v3, ptr %p3, align 64
  store <16 x i32> %v4, ptr %p4, align 64
  store <16 x i32> %v5, ptr %p5, align 64
  store <16 x i32> %v6, ptr %p6, align 64
  store <16 x i32> %v7, ptr %p7, align 64

  %r_next = add nuw i64 %r, 1
  %more_r = icmp ult i64 %r_next, 16
  br i1 %more_r, label %row_store, label %exit

exit:
  ret void
}

; ============================================================================
; 2x4 microkernel: C[32, 64] = A[32, 2*k_pairs] * W[64, 2*k_pairs]^T
; ============================================================================
define void @ace_micro_2x4_bf16(ptr noalias %a_packed,
                                ptr noalias %w_packed,
                                ptr noalias %c_out,
                                i64 %k_pairs,
                                i64 %ldc_elems) {
entry:
  %z0 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z1 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z2 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z3 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z4 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z5 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z6 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z7 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %has_k = icmp ugt i64 %k_pairs, 0
  br i1 %has_k, label %k_loop, label %store_init

k_loop:
  %kp = phi i64 [0, %entry], [%kp_next, %k_loop]
  %t0 = phi x86_amx [%z0, %entry], [%t0_next, %k_loop]
  %t1 = phi x86_amx [%z1, %entry], [%t1_next, %k_loop]
  %t2 = phi x86_amx [%z2, %entry], [%t2_next, %k_loop]
  %t3 = phi x86_amx [%z3, %entry], [%t3_next, %k_loop]
  %t4 = phi x86_amx [%z4, %entry], [%t4_next, %k_loop]
  %t5 = phi x86_amx [%z5, %entry], [%t5_next, %k_loop]
  %t6 = phi x86_amx [%z6, %entry], [%t6_next, %k_loop]
  %t7 = phi x86_amx [%z7, %entry], [%t7_next, %k_loop]

  %a_base = shl i64 %kp, 1
  %ai1 = or disjoint i64 %a_base, 1
  %a0_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %a_base
  %a1_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %ai1

  %w_base = shl i64 %kp, 2
  %wi1 = or disjoint i64 %w_base, 1
  %wi2 = or disjoint i64 %w_base, 2
  %wi3 = or disjoint i64 %w_base, 3
  %w0_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %w_base
  %w1_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi1
  %w2_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi2
  %w3_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi3

  %a0 = load <32 x bfloat>, ptr %a0_ptr, align 64
  %a1 = load <32 x bfloat>, ptr %a1_ptr, align 64
  %w0 = load <32 x bfloat>, ptr %w0_ptr, align 64
  %w1 = load <32 x bfloat>, ptr %w1_ptr, align 64
  %w2 = load <32 x bfloat>, ptr %w2_ptr, align 64
  %w3 = load <32 x bfloat>, ptr %w3_ptr, align 64

  %t0_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t0, <32 x bfloat> %a0, <32 x bfloat> %w0)
  %t1_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t1, <32 x bfloat> %a0, <32 x bfloat> %w1)
  %t2_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t2, <32 x bfloat> %a0, <32 x bfloat> %w2)
  %t3_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t3, <32 x bfloat> %a0, <32 x bfloat> %w3)
  %t4_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t4, <32 x bfloat> %a1, <32 x bfloat> %w0)
  %t5_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t5, <32 x bfloat> %a1, <32 x bfloat> %w1)
  %t6_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t6, <32 x bfloat> %a1, <32 x bfloat> %w2)
  %t7_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t7, <32 x bfloat> %a1, <32 x bfloat> %w3)

  %kp_next = add nuw i64 %kp, 1
  %more_k = icmp ult i64 %kp_next, %k_pairs
  br i1 %more_k, label %k_loop, label %store_init

store_init:
  %f0 = phi x86_amx [%z0, %entry], [%t0_next, %k_loop]
  %f1 = phi x86_amx [%z1, %entry], [%t1_next, %k_loop]
  %f2 = phi x86_amx [%z2, %entry], [%t2_next, %k_loop]
  %f3 = phi x86_amx [%z3, %entry], [%t3_next, %k_loop]
  %f4 = phi x86_amx [%z4, %entry], [%t4_next, %k_loop]
  %f5 = phi x86_amx [%z5, %entry], [%t5_next, %k_loop]
  %f6 = phi x86_amx [%z6, %entry], [%t6_next, %k_loop]
  %f7 = phi x86_amx [%z7, %entry], [%t7_next, %k_loop]
  %stride16 = shl i64 %ldc_elems, 4
  %c_mb1 = getelementptr float, ptr %c_out, i64 %stride16
  br label %row_store

row_store:
  %r = phi i64 [0, %store_init], [%r_next, %row_store]
  %r32 = trunc i64 %r to i32
  %row_off = mul i64 %r, %ldc_elems

  %v0 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f0, i32 %r32)
  %v1 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f1, i32 %r32)
  %v2 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f2, i32 %r32)
  %v3 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f3, i32 %r32)
  %v4 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f4, i32 %r32)
  %v5 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f5, i32 %r32)
  %v6 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f6, i32 %r32)
  %v7 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f7, i32 %r32)

  %r0 = getelementptr float, ptr %c_out, i64 %row_off
  %r0_1 = getelementptr float, ptr %r0, i64 16
  %r0_2 = getelementptr float, ptr %r0, i64 32
  %r0_3 = getelementptr float, ptr %r0, i64 48
  %r1 = getelementptr float, ptr %c_mb1, i64 %row_off
  %r1_1 = getelementptr float, ptr %r1, i64 16
  %r1_2 = getelementptr float, ptr %r1, i64 32
  %r1_3 = getelementptr float, ptr %r1, i64 48

  store <16 x i32> %v0, ptr %r0, align 64
  store <16 x i32> %v1, ptr %r0_1, align 64
  store <16 x i32> %v2, ptr %r0_2, align 64
  store <16 x i32> %v3, ptr %r0_3, align 64
  store <16 x i32> %v4, ptr %r1, align 64
  store <16 x i32> %v5, ptr %r1_1, align 64
  store <16 x i32> %v6, ptr %r1_2, align 64
  store <16 x i32> %v7, ptr %r1_3, align 64

  %r_next = add nuw i64 %r, 1
  %more_r = icmp ult i64 %r_next, 16
  br i1 %more_r, label %row_store, label %exit

exit:
  ret void
}

; ============================================================================
; 4x2 microkernel (beta=0): C[64, 32] = A[64, 2*k_pairs] * W[32, 2*k_pairs]^T
; ============================================================================
define void @ace_micro_4x2_bf16(ptr noalias %a_packed,
                                ptr noalias %w_packed,
                                ptr noalias %c_out,
                                i64 %k_pairs,
                                i64 %ldc_elems) {
entry:
  %z0 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z1 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z2 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z3 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z4 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z5 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z6 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z7 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %has_k = icmp ugt i64 %k_pairs, 0
  br i1 %has_k, label %k_loop, label %store_init

k_loop:
  %kp = phi i64 [0, %entry], [%kp_next, %k_loop]
  %t0 = phi x86_amx [%z0, %entry], [%t0_next, %k_loop]
  %t1 = phi x86_amx [%z1, %entry], [%t1_next, %k_loop]
  %t2 = phi x86_amx [%z2, %entry], [%t2_next, %k_loop]
  %t3 = phi x86_amx [%z3, %entry], [%t3_next, %k_loop]
  %t4 = phi x86_amx [%z4, %entry], [%t4_next, %k_loop]
  %t5 = phi x86_amx [%z5, %entry], [%t5_next, %k_loop]
  %t6 = phi x86_amx [%z6, %entry], [%t6_next, %k_loop]
  %t7 = phi x86_amx [%z7, %entry], [%t7_next, %k_loop]

  %a_base = shl i64 %kp, 2
  %ai1 = or disjoint i64 %a_base, 1
  %ai2 = or disjoint i64 %a_base, 2
  %ai3 = or disjoint i64 %a_base, 3
  %a0_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %a_base
  %a1_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %ai1
  %a2_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %ai2
  %a3_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %ai3

  %w_base = shl i64 %kp, 1
  %wi1 = or disjoint i64 %w_base, 1
  %w0_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %w_base
  %w1_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi1

  %a0 = load <32 x bfloat>, ptr %a0_ptr, align 64
  %a1 = load <32 x bfloat>, ptr %a1_ptr, align 64
  %a2 = load <32 x bfloat>, ptr %a2_ptr, align 64
  %a3 = load <32 x bfloat>, ptr %a3_ptr, align 64
  %w0 = load <32 x bfloat>, ptr %w0_ptr, align 64
  %w1 = load <32 x bfloat>, ptr %w1_ptr, align 64

  %t0_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t0, <32 x bfloat> %a0, <32 x bfloat> %w0)
  %t1_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t1, <32 x bfloat> %a0, <32 x bfloat> %w1)
  %t2_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t2, <32 x bfloat> %a1, <32 x bfloat> %w0)
  %t3_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t3, <32 x bfloat> %a1, <32 x bfloat> %w1)
  %t4_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t4, <32 x bfloat> %a2, <32 x bfloat> %w0)
  %t5_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t5, <32 x bfloat> %a2, <32 x bfloat> %w1)
  %t6_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t6, <32 x bfloat> %a3, <32 x bfloat> %w0)
  %t7_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t7, <32 x bfloat> %a3, <32 x bfloat> %w1)

  %kp_next = add nuw i64 %kp, 1
  %more_k = icmp ult i64 %kp_next, %k_pairs
  br i1 %more_k, label %k_loop, label %store_init

store_init:
  %f0 = phi x86_amx [%z0, %entry], [%t0_next, %k_loop]
  %f1 = phi x86_amx [%z1, %entry], [%t1_next, %k_loop]
  %f2 = phi x86_amx [%z2, %entry], [%t2_next, %k_loop]
  %f3 = phi x86_amx [%z3, %entry], [%t3_next, %k_loop]
  %f4 = phi x86_amx [%z4, %entry], [%t4_next, %k_loop]
  %f5 = phi x86_amx [%z5, %entry], [%t5_next, %k_loop]
  %f6 = phi x86_amx [%z6, %entry], [%t6_next, %k_loop]
  %f7 = phi x86_amx [%z7, %entry], [%t7_next, %k_loop]
  %stride16 = shl i64 %ldc_elems, 4
  %c_mb1 = getelementptr float, ptr %c_out, i64 %stride16
  %c_mb2 = getelementptr float, ptr %c_mb1, i64 %stride16
  %c_mb3 = getelementptr float, ptr %c_mb2, i64 %stride16
  br label %row_store

row_store:
  %r = phi i64 [0, %store_init], [%r_next, %row_store]
  %r32 = trunc i64 %r to i32
  %row_off = mul i64 %r, %ldc_elems
  %row_off_n1 = add i64 %row_off, 16

  %v0 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f0, i32 %r32)
  %v1 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f1, i32 %r32)
  %v2 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f2, i32 %r32)
  %v3 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f3, i32 %r32)
  %v4 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f4, i32 %r32)
  %v5 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f5, i32 %r32)
  %v6 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f6, i32 %r32)
  %v7 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f7, i32 %r32)

  %p0 = getelementptr float, ptr %c_out, i64 %row_off
  %p1 = getelementptr float, ptr %c_out, i64 %row_off_n1
  %p2 = getelementptr float, ptr %c_mb1, i64 %row_off
  %p3 = getelementptr float, ptr %c_mb1, i64 %row_off_n1
  %p4 = getelementptr float, ptr %c_mb2, i64 %row_off
  %p5 = getelementptr float, ptr %c_mb2, i64 %row_off_n1
  %p6 = getelementptr float, ptr %c_mb3, i64 %row_off
  %p7 = getelementptr float, ptr %c_mb3, i64 %row_off_n1

  store <16 x i32> %v0, ptr %p0, align 64
  store <16 x i32> %v1, ptr %p1, align 64
  store <16 x i32> %v2, ptr %p2, align 64
  store <16 x i32> %v3, ptr %p3, align 64
  store <16 x i32> %v4, ptr %p4, align 64
  store <16 x i32> %v5, ptr %p5, align 64
  store <16 x i32> %v6, ptr %p6, align 64
  store <16 x i32> %v7, ptr %p7, align 64

  %r_next = add nuw i64 %r, 1
  %more_r = icmp ult i64 %r_next, 16
  br i1 %more_r, label %row_store, label %exit

exit:
  ret void
}

; ============================================================================
; 4x2 K-blocked accumulating microkernel:
;   acc_c == 0: C[64, 32]  = A_blk * W_blk^T
;   acc_c != 0: C[64, 32] += A_blk * W_blk^T  (reloads L2-hot C via tilemovrowinsert)
; ============================================================================
define void @ace_micro_4x2_bf16_kblk(ptr noalias %a_packed,
                                     ptr noalias %w_packed,
                                     ptr noalias %c_out,
                                     i64 %k_pairs,
                                     i64 %ldc_elems,
                                     i32 %acc_c) {
entry:
  %z0 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z1 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z2 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z3 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z4 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z5 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z6 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z7 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %stride16 = shl i64 %ldc_elems, 4
  %c_mb1 = getelementptr float, ptr %c_out, i64 %stride16
  %c_mb2 = getelementptr float, ptr %c_mb1, i64 %stride16
  %c_mb3 = getelementptr float, ptr %c_mb2, i64 %stride16
  %do_acc = icmp ne i32 %acc_c, 0
  br i1 %do_acc, label %load_loop, label %k_entry

load_loop:
  %lr = phi i64 [0, %entry], [%lr_next, %load_loop]
  %l0 = phi x86_amx [%z0, %entry], [%l0_next, %load_loop]
  %l1 = phi x86_amx [%z1, %entry], [%l1_next, %load_loop]
  %l2 = phi x86_amx [%z2, %entry], [%l2_next, %load_loop]
  %l3 = phi x86_amx [%z3, %entry], [%l3_next, %load_loop]
  %l4 = phi x86_amx [%z4, %entry], [%l4_next, %load_loop]
  %l5 = phi x86_amx [%z5, %entry], [%l5_next, %load_loop]
  %l6 = phi x86_amx [%z6, %entry], [%l6_next, %load_loop]
  %l7 = phi x86_amx [%z7, %entry], [%l7_next, %load_loop]
  %lr32 = trunc i64 %lr to i32
  %lrow = mul i64 %lr, %ldc_elems
  %lrow_n1 = add i64 %lrow, 16

  %lp0 = getelementptr float, ptr %c_out, i64 %lrow
  %lp1 = getelementptr float, ptr %c_out, i64 %lrow_n1
  %lp2 = getelementptr float, ptr %c_mb1, i64 %lrow
  %lp3 = getelementptr float, ptr %c_mb1, i64 %lrow_n1
  %lp4 = getelementptr float, ptr %c_mb2, i64 %lrow
  %lp5 = getelementptr float, ptr %c_mb2, i64 %lrow_n1
  %lp6 = getelementptr float, ptr %c_mb3, i64 %lrow
  %lp7 = getelementptr float, ptr %c_mb3, i64 %lrow_n1

  %lv0 = load <16 x i32>, ptr %lp0, align 64
  %lv1 = load <16 x i32>, ptr %lp1, align 64
  %lv2 = load <16 x i32>, ptr %lp2, align 64
  %lv3 = load <16 x i32>, ptr %lp3, align 64
  %lv4 = load <16 x i32>, ptr %lp4, align 64
  %lv5 = load <16 x i32>, ptr %lp5, align 64
  %lv6 = load <16 x i32>, ptr %lp6, align 64
  %lv7 = load <16 x i32>, ptr %lp7, align 64

  %l0_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l0, <16 x i32> %lv0, i32 %lr32)
  %l1_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l1, <16 x i32> %lv1, i32 %lr32)
  %l2_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l2, <16 x i32> %lv2, i32 %lr32)
  %l3_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l3, <16 x i32> %lv3, i32 %lr32)
  %l4_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l4, <16 x i32> %lv4, i32 %lr32)
  %l5_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l5, <16 x i32> %lv5, i32 %lr32)
  %l6_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l6, <16 x i32> %lv6, i32 %lr32)
  %l7_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l7, <16 x i32> %lv7, i32 %lr32)

  %lr_next = add nuw i64 %lr, 1
  %more_l = icmp ult i64 %lr_next, 16
  br i1 %more_l, label %load_loop, label %k_entry

k_entry:
  %i0 = phi x86_amx [%z0, %entry], [%l0_next, %load_loop]
  %i1 = phi x86_amx [%z1, %entry], [%l1_next, %load_loop]
  %i2 = phi x86_amx [%z2, %entry], [%l2_next, %load_loop]
  %i3 = phi x86_amx [%z3, %entry], [%l3_next, %load_loop]
  %i4 = phi x86_amx [%z4, %entry], [%l4_next, %load_loop]
  %i5 = phi x86_amx [%z5, %entry], [%l5_next, %load_loop]
  %i6 = phi x86_amx [%z6, %entry], [%l6_next, %load_loop]
  %i7 = phi x86_amx [%z7, %entry], [%l7_next, %load_loop]
  %has_k = icmp ugt i64 %k_pairs, 0
  br i1 %has_k, label %k_loop, label %store_init

k_loop:
  %kp = phi i64 [0, %k_entry], [%kp_next, %k_loop]
  %t0 = phi x86_amx [%i0, %k_entry], [%t0_next, %k_loop]
  %t1 = phi x86_amx [%i1, %k_entry], [%t1_next, %k_loop]
  %t2 = phi x86_amx [%i2, %k_entry], [%t2_next, %k_loop]
  %t3 = phi x86_amx [%i3, %k_entry], [%t3_next, %k_loop]
  %t4 = phi x86_amx [%i4, %k_entry], [%t4_next, %k_loop]
  %t5 = phi x86_amx [%i5, %k_entry], [%t5_next, %k_loop]
  %t6 = phi x86_amx [%i6, %k_entry], [%t6_next, %k_loop]
  %t7 = phi x86_amx [%i7, %k_entry], [%t7_next, %k_loop]

  %a_base = shl i64 %kp, 2
  %ai1 = or disjoint i64 %a_base, 1
  %ai2 = or disjoint i64 %a_base, 2
  %ai3 = or disjoint i64 %a_base, 3
  %a0_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %a_base
  %a1_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %ai1
  %a2_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %ai2
  %a3_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %ai3

  %w_base = shl i64 %kp, 1
  %wi1 = or disjoint i64 %w_base, 1
  %w0_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %w_base
  %w1_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi1

  %a0 = load <32 x bfloat>, ptr %a0_ptr, align 64
  %a1 = load <32 x bfloat>, ptr %a1_ptr, align 64
  %a2 = load <32 x bfloat>, ptr %a2_ptr, align 64
  %a3 = load <32 x bfloat>, ptr %a3_ptr, align 64
  %w0 = load <32 x bfloat>, ptr %w0_ptr, align 64
  %w1 = load <32 x bfloat>, ptr %w1_ptr, align 64

  %t0_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t0, <32 x bfloat> %a0, <32 x bfloat> %w0)
  %t1_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t1, <32 x bfloat> %a0, <32 x bfloat> %w1)
  %t2_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t2, <32 x bfloat> %a1, <32 x bfloat> %w0)
  %t3_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t3, <32 x bfloat> %a1, <32 x bfloat> %w1)
  %t4_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t4, <32 x bfloat> %a2, <32 x bfloat> %w0)
  %t5_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t5, <32 x bfloat> %a2, <32 x bfloat> %w1)
  %t6_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t6, <32 x bfloat> %a3, <32 x bfloat> %w0)
  %t7_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t7, <32 x bfloat> %a3, <32 x bfloat> %w1)

  %kp_next = add nuw i64 %kp, 1
  %more_k = icmp ult i64 %kp_next, %k_pairs
  br i1 %more_k, label %k_loop, label %store_init

store_init:
  %f0 = phi x86_amx [%i0, %k_entry], [%t0_next, %k_loop]
  %f1 = phi x86_amx [%i1, %k_entry], [%t1_next, %k_loop]
  %f2 = phi x86_amx [%i2, %k_entry], [%t2_next, %k_loop]
  %f3 = phi x86_amx [%i3, %k_entry], [%t3_next, %k_loop]
  %f4 = phi x86_amx [%i4, %k_entry], [%t4_next, %k_loop]
  %f5 = phi x86_amx [%i5, %k_entry], [%t5_next, %k_loop]
  %f6 = phi x86_amx [%i6, %k_entry], [%t6_next, %k_loop]
  %f7 = phi x86_amx [%i7, %k_entry], [%t7_next, %k_loop]
  br label %row_store

row_store:
  %r = phi i64 [0, %store_init], [%r_next, %row_store]
  %r32 = trunc i64 %r to i32
  %row_off = mul i64 %r, %ldc_elems
  %row_off_n1 = add i64 %row_off, 16

  %v0 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f0, i32 %r32)
  %v1 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f1, i32 %r32)
  %v2 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f2, i32 %r32)
  %v3 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f3, i32 %r32)
  %v4 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f4, i32 %r32)
  %v5 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f5, i32 %r32)
  %v6 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f6, i32 %r32)
  %v7 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %f7, i32 %r32)

  %p0 = getelementptr float, ptr %c_out, i64 %row_off
  %p1 = getelementptr float, ptr %c_out, i64 %row_off_n1
  %p2 = getelementptr float, ptr %c_mb1, i64 %row_off
  %p3 = getelementptr float, ptr %c_mb1, i64 %row_off_n1
  %p4 = getelementptr float, ptr %c_mb2, i64 %row_off
  %p5 = getelementptr float, ptr %c_mb2, i64 %row_off_n1
  %p6 = getelementptr float, ptr %c_mb3, i64 %row_off
  %p7 = getelementptr float, ptr %c_mb3, i64 %row_off_n1

  store <16 x i32> %v0, ptr %p0, align 64
  store <16 x i32> %v1, ptr %p1, align 64
  store <16 x i32> %v2, ptr %p2, align 64
  store <16 x i32> %v3, ptr %p3, align 64
  store <16 x i32> %v4, ptr %p4, align 64
  store <16 x i32> %v5, ptr %p5, align 64
  store <16 x i32> %v6, ptr %p6, align 64
  store <16 x i32> %v7, ptr %p7, align 64

  %r_next = add nuw i64 %r, 1
  %more_r = icmp ult i64 %r_next, 16
  br i1 %more_r, label %row_store, label %exit

exit:
  ret void
}

; ============================================================================
; 4x2 K-blocked + Native TCVTROWPS2BF16L/H + VPORD Fused PIM KV Epilogue:
;   Writes 64 tokens x 32 cols directly in DDR DIMM-PIM bank-local VNNI-2 BF16:
;     kv_bank_dst[tok_pair (0..31)][n_block (0..1)][col (0..15)][2_toks]
;   Total output per 64x32 panel = 32 tok_pairs * 2 n_blocks * 64B = 4 KiB
;   (exact 2x smaller than 8 KiB FP32 c_out, ZERO intermediate FP32 store!)
; ============================================================================
define void @ace_micro_4x2_bf16_kv_tcvt(ptr noalias %a_packed,
                                        ptr noalias %w_packed,
                                        ptr noalias %c_partial,
                                        ptr noalias %kv_bank_dst,
                                        i64 %k_pairs,
                                        i64 %ldc_elems,
                                        i32 %acc_c) {
entry:
  %z0 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z1 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z2 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z3 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z4 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z5 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z6 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %z7 = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %stride16 = shl i64 %ldc_elems, 4
  %c_mb1 = getelementptr float, ptr %c_partial, i64 %stride16
  %c_mb2 = getelementptr float, ptr %c_mb1, i64 %stride16
  %c_mb3 = getelementptr float, ptr %c_mb2, i64 %stride16
  %do_acc = icmp ne i32 %acc_c, 0
  br i1 %do_acc, label %load_loop, label %k_entry

load_loop:
  %lr = phi i64 [0, %entry], [%lr_next, %load_loop]
  %l0 = phi x86_amx [%z0, %entry], [%l0_next, %load_loop]
  %l1 = phi x86_amx [%z1, %entry], [%l1_next, %load_loop]
  %l2 = phi x86_amx [%z2, %entry], [%l2_next, %load_loop]
  %l3 = phi x86_amx [%z3, %entry], [%l3_next, %load_loop]
  %l4 = phi x86_amx [%z4, %entry], [%l4_next, %load_loop]
  %l5 = phi x86_amx [%z5, %entry], [%l5_next, %load_loop]
  %l6 = phi x86_amx [%z6, %entry], [%l6_next, %load_loop]
  %l7 = phi x86_amx [%z7, %entry], [%l7_next, %load_loop]
  %lr32 = trunc i64 %lr to i32
  %lrow = mul i64 %lr, %ldc_elems
  %lrow_n1 = add i64 %lrow, 16

  %lp0 = getelementptr float, ptr %c_partial, i64 %lrow
  %lp1 = getelementptr float, ptr %c_partial, i64 %lrow_n1
  %lp2 = getelementptr float, ptr %c_mb1, i64 %lrow
  %lp3 = getelementptr float, ptr %c_mb1, i64 %lrow_n1
  %lp4 = getelementptr float, ptr %c_mb2, i64 %lrow
  %lp5 = getelementptr float, ptr %c_mb2, i64 %lrow_n1
  %lp6 = getelementptr float, ptr %c_mb3, i64 %lrow
  %lp7 = getelementptr float, ptr %c_mb3, i64 %lrow_n1

  %lv0 = load <16 x i32>, ptr %lp0, align 64
  %lv1 = load <16 x i32>, ptr %lp1, align 64
  %lv2 = load <16 x i32>, ptr %lp2, align 64
  %lv3 = load <16 x i32>, ptr %lp3, align 64
  %lv4 = load <16 x i32>, ptr %lp4, align 64
  %lv5 = load <16 x i32>, ptr %lp5, align 64
  %lv6 = load <16 x i32>, ptr %lp6, align 64
  %lv7 = load <16 x i32>, ptr %lp7, align 64

  %l0_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l0, <16 x i32> %lv0, i32 %lr32)
  %l1_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l1, <16 x i32> %lv1, i32 %lr32)
  %l2_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l2, <16 x i32> %lv2, i32 %lr32)
  %l3_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l3, <16 x i32> %lv3, i32 %lr32)
  %l4_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l4, <16 x i32> %lv4, i32 %lr32)
  %l5_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l5, <16 x i32> %lv5, i32 %lr32)
  %l6_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l6, <16 x i32> %lv6, i32 %lr32)
  %l7_next = call x86_amx @llvm.x86.acev1.tilemovrowinsert.internal(i16 16, i16 64, x86_amx %l7, <16 x i32> %lv7, i32 %lr32)

  %lr_next = add nuw i64 %lr, 1
  %more_l = icmp ult i64 %lr_next, 16
  br i1 %more_l, label %load_loop, label %k_entry

k_entry:
  %i0 = phi x86_amx [%z0, %entry], [%l0_next, %load_loop]
  %i1 = phi x86_amx [%z1, %entry], [%l1_next, %load_loop]
  %i2 = phi x86_amx [%z2, %entry], [%l2_next, %load_loop]
  %i3 = phi x86_amx [%z3, %entry], [%l3_next, %load_loop]
  %i4 = phi x86_amx [%z4, %entry], [%l4_next, %load_loop]
  %i5 = phi x86_amx [%z5, %entry], [%l5_next, %load_loop]
  %i6 = phi x86_amx [%z6, %entry], [%l6_next, %load_loop]
  %i7 = phi x86_amx [%z7, %entry], [%l7_next, %load_loop]
  %has_k = icmp ugt i64 %k_pairs, 0
  br i1 %has_k, label %k_loop, label %kv_init

k_loop:
  %kp = phi i64 [0, %k_entry], [%kp_next, %k_loop]
  %t0 = phi x86_amx [%i0, %k_entry], [%t0_next, %k_loop]
  %t1 = phi x86_amx [%i1, %k_entry], [%t1_next, %k_loop]
  %t2 = phi x86_amx [%i2, %k_entry], [%t2_next, %k_loop]
  %t3 = phi x86_amx [%i3, %k_entry], [%t3_next, %k_loop]
  %t4 = phi x86_amx [%i4, %k_entry], [%t4_next, %k_loop]
  %t5 = phi x86_amx [%i5, %k_entry], [%t5_next, %k_loop]
  %t6 = phi x86_amx [%i6, %k_entry], [%t6_next, %k_loop]
  %t7 = phi x86_amx [%i7, %k_entry], [%t7_next, %k_loop]

  %a_base = shl i64 %kp, 2
  %ai1 = or disjoint i64 %a_base, 1
  %ai2 = or disjoint i64 %a_base, 2
  %ai3 = or disjoint i64 %a_base, 3
  %a0_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %a_base
  %a1_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %ai1
  %a2_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %ai2
  %a3_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %ai3

  %w_base = shl i64 %kp, 1
  %wi1 = or disjoint i64 %w_base, 1
  %w0_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %w_base
  %w1_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %wi1

  %a0 = load <32 x bfloat>, ptr %a0_ptr, align 64
  %a1 = load <32 x bfloat>, ptr %a1_ptr, align 64
  %a2 = load <32 x bfloat>, ptr %a2_ptr, align 64
  %a3 = load <32 x bfloat>, ptr %a3_ptr, align 64
  %w0 = load <32 x bfloat>, ptr %w0_ptr, align 64
  %w1 = load <32 x bfloat>, ptr %w1_ptr, align 64

  %t0_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t0, <32 x bfloat> %a0, <32 x bfloat> %w0)
  %t1_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t1, <32 x bfloat> %a0, <32 x bfloat> %w1)
  %t2_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t2, <32 x bfloat> %a1, <32 x bfloat> %w0)
  %t3_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t3, <32 x bfloat> %a1, <32 x bfloat> %w1)
  %t4_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t4, <32 x bfloat> %a2, <32 x bfloat> %w0)
  %t5_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t5, <32 x bfloat> %a2, <32 x bfloat> %w1)
  %t6_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t6, <32 x bfloat> %a3, <32 x bfloat> %w0)
  %t7_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %t7, <32 x bfloat> %a3, <32 x bfloat> %w1)

  %kp_next = add nuw i64 %kp, 1
  %more_k = icmp ult i64 %kp_next, %k_pairs
  br i1 %more_k, label %k_loop, label %kv_init

kv_init:
  %f0 = phi x86_amx [%i0, %k_entry], [%t0_next, %k_loop]
  %f1 = phi x86_amx [%i1, %k_entry], [%t1_next, %k_loop]
  %f2 = phi x86_amx [%i2, %k_entry], [%t2_next, %k_loop]
  %f3 = phi x86_amx [%i3, %k_entry], [%t3_next, %k_loop]
  %f4 = phi x86_amx [%i4, %k_entry], [%t4_next, %k_loop]
  %f5 = phi x86_amx [%i5, %k_entry], [%t5_next, %k_loop]
  %f6 = phi x86_amx [%i6, %k_entry], [%t6_next, %k_loop]
  %f7 = phi x86_amx [%i7, %k_entry], [%t7_next, %k_loop]
  ; 4 mb blocks x 8 token pairs x 2 ZMM (128B) per token pair:
  ;   mb0 -> offset 0..15 ZMMs, mb1 -> 16..31, mb2 -> 32..47, mb3 -> 48..63
  %kv_mb1 = getelementptr <16 x i32>, ptr %kv_bank_dst, i64 16
  %kv_mb2 = getelementptr <16 x i32>, ptr %kv_bank_dst, i64 32
  %kv_mb3 = getelementptr <16 x i32>, ptr %kv_bank_dst, i64 48
  br label %kv_store

kv_store:
  %p = phi i64 [0, %kv_init], [%p_next, %kv_store]
  %re64 = shl i64 %p, 1
  %ro64 = or disjoint i64 %re64, 1
  %re = trunc i64 %re64 to i32
  %ro = trunc i64 %ro64 to i32

  ; Tile 0 & 1 (mb=0)
  %lo0 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16l.internal(i16 16, i16 64, x86_amx %f0, i32 %re)
  %hi0 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16h.internal(i16 16, i16 64, x86_amx %f0, i32 %ro)
  %lo1 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16l.internal(i16 16, i16 64, x86_amx %f1, i32 %re)
  %hi1 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16h.internal(i16 16, i16 64, x86_amx %f1, i32 %ro)
  %lo0_i = bitcast <32 x bfloat> %lo0 to <16 x i32>
  %hi0_i = bitcast <32 x bfloat> %hi0 to <16 x i32>
  %lo1_i = bitcast <32 x bfloat> %lo1 to <16 x i32>
  %hi1_i = bitcast <32 x bfloat> %hi1 to <16 x i32>
  %b0 = or <16 x i32> %lo0_i, %hi0_i
  %b1 = or <16 x i32> %lo1_i, %hi1_i

  ; Tile 2 & 3 (mb=1)
  %lo2 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16l.internal(i16 16, i16 64, x86_amx %f2, i32 %re)
  %hi2 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16h.internal(i16 16, i16 64, x86_amx %f2, i32 %ro)
  %lo3 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16l.internal(i16 16, i16 64, x86_amx %f3, i32 %re)
  %hi3 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16h.internal(i16 16, i16 64, x86_amx %f3, i32 %ro)
  %lo2_i = bitcast <32 x bfloat> %lo2 to <16 x i32>
  %hi2_i = bitcast <32 x bfloat> %hi2 to <16 x i32>
  %lo3_i = bitcast <32 x bfloat> %lo3 to <16 x i32>
  %hi3_i = bitcast <32 x bfloat> %hi3 to <16 x i32>
  %b2 = or <16 x i32> %lo2_i, %hi2_i
  %b3 = or <16 x i32> %lo3_i, %hi3_i

  ; Tile 4 & 5 (mb=2)
  %lo4 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16l.internal(i16 16, i16 64, x86_amx %f4, i32 %re)
  %hi4 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16h.internal(i16 16, i16 64, x86_amx %f4, i32 %ro)
  %lo5 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16l.internal(i16 16, i16 64, x86_amx %f5, i32 %re)
  %hi5 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16h.internal(i16 16, i16 64, x86_amx %f5, i32 %ro)
  %lo4_i = bitcast <32 x bfloat> %lo4 to <16 x i32>
  %hi4_i = bitcast <32 x bfloat> %hi4 to <16 x i32>
  %lo5_i = bitcast <32 x bfloat> %lo5 to <16 x i32>
  %hi5_i = bitcast <32 x bfloat> %hi5 to <16 x i32>
  %b4 = or <16 x i32> %lo4_i, %hi4_i
  %b5 = or <16 x i32> %lo5_i, %hi5_i

  ; Tile 6 & 7 (mb=3)
  %lo6 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16l.internal(i16 16, i16 64, x86_amx %f6, i32 %re)
  %hi6 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16h.internal(i16 16, i16 64, x86_amx %f6, i32 %ro)
  %lo7 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16l.internal(i16 16, i16 64, x86_amx %f7, i32 %re)
  %hi7 = call <32 x bfloat> @llvm.x86.acev1.tcvtrowps2bf16h.internal(i16 16, i16 64, x86_amx %f7, i32 %ro)
  %lo6_i = bitcast <32 x bfloat> %lo6 to <16 x i32>
  %hi6_i = bitcast <32 x bfloat> %hi6 to <16 x i32>
  %lo7_i = bitcast <32 x bfloat> %lo7 to <16 x i32>
  %hi7_i = bitcast <32 x bfloat> %hi7 to <16 x i32>
  %b6 = or <16 x i32> %lo6_i, %hi6_i
  %b7 = or <16 x i32> %lo7_i, %hi7_i

  %k0 = getelementptr <16 x i32>, ptr %kv_bank_dst, i64 %re64
  %k1 = getelementptr <16 x i32>, ptr %kv_bank_dst, i64 %ro64
  %k2 = getelementptr <16 x i32>, ptr %kv_mb1, i64 %re64
  %k3 = getelementptr <16 x i32>, ptr %kv_mb1, i64 %ro64
  %k4 = getelementptr <16 x i32>, ptr %kv_mb2, i64 %re64
  %k5 = getelementptr <16 x i32>, ptr %kv_mb2, i64 %ro64
  %k6 = getelementptr <16 x i32>, ptr %kv_mb3, i64 %re64
  %k7 = getelementptr <16 x i32>, ptr %kv_mb3, i64 %ro64

  store <16 x i32> %b0, ptr %k0, align 64
  store <16 x i32> %b1, ptr %k1, align 64
  store <16 x i32> %b2, ptr %k2, align 64
  store <16 x i32> %b3, ptr %k3, align 64
  store <16 x i32> %b4, ptr %k4, align 64
  store <16 x i32> %b5, ptr %k5, align 64
  store <16 x i32> %b6, ptr %k6, align 64
  store <16 x i32> %b7, ptr %k7, align 64

  %p_next = add nuw i64 %p, 1
  %more_p = icmp ult i64 %p_next, 8
  br i1 %more_p, label %kv_store, label %exit

exit:
  ret void
}
