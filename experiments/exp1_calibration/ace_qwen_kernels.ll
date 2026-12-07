; Exp 1A: Dynamic M-Aware Multi-Tile ACE v1.15 BF16 Microkernels (T0..T7, zero tile spills)
;   1) ace_micro_1x8_bf16: 16x128 output block (1 A + 8 W loads -> 8 TOP2BF16PS, M <= 16)
;   2) ace_micro_2x4_bf16: 32x64  output block (2 A + 4 W loads -> 8 TOP2BF16PS, M = 17..32)
;   3) ace_micro_4x2_bf16: 64x32  output block (4 A + 2 W loads -> 8 TOP2BF16PS, M >= 33)

target triple = "x86_64-unknown-linux-gnu"

declare x86_amx @llvm.x86.acev1.tilezero.internal(i16, i16)
declare x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16, i16, x86_amx, <32 x bfloat>, <32 x bfloat>)
declare <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16, i16, x86_amx, i32)

; ============================================================================
; 1x8 microkernel: C[16, 128] = A[16, 2*k_pairs] * W[128, 2*k_pairs]^T
;   a_packed: [k_pairs][1][32 x bf16]
;   w_packed: [k_pairs][8][32 x bf16]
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
;   a_packed: [k_pairs][2][32 x bf16]
;   w_packed: [k_pairs][4][32 x bf16]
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
; 4x2 microkernel: C[64, 32] = A[64, 2*k_pairs] * W[32, 2*k_pairs]^T
;   a_packed: [k_pairs][4][32 x bf16]
;   w_packed: [k_pairs][2][32 x bf16]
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
