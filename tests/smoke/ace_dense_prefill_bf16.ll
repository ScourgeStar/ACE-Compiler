; Dense 4x2 Multi-Tile ACE Prefill BF16 Microkernel (M=64, N=32, K=2*k_pairs)
; Uses all 8 architectural ACE Palette 2 tile registers (T0..T7):
;   4 M-blocks (16 rows each) x 2 N-blocks (16 cols each) -> 64x32 FP32 output.
; Per K-pair step: 6 ZMM loads (4 A + 2 W) feed 8 TOP2BF16PS outer products (0.75 loads/OP).

target triple = "x86_64-unknown-linux-gnu"

declare x86_amx @llvm.x86.acev1.tilezero.internal(i16, i16)
declare x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16, i16, x86_amx, <32 x bfloat>, <32 x bfloat>)
declare <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16, i16, x86_amx, i32)

; void ace_dense_prefill_4x2_bf16(
;   ptr %a_packed,  // [k_pairs][4][32 x bf16], 64B aligned (each 16 rows x 2 k-elems)
;   ptr %w_packed,  // [k_pairs][2][32 x bf16], 64B aligned (each 16 cols x 2 k-elems)
;   ptr %c_out,     // float [64][ldc_elems], 64B aligned
;   i64 %k_pairs,   // K / 2
;   i64 %ldc_elems  // output row stride in floats (multiple of 16, >= 32)
; )
define void @ace_dense_prefill_4x2_bf16(ptr noalias %a_packed,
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
  %a_idx1 = or disjoint i64 %a_base, 1
  %a_idx2 = or disjoint i64 %a_base, 2
  %a_idx3 = or disjoint i64 %a_base, 3

  %a0_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %a_base
  %a1_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %a_idx1
  %a2_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %a_idx2
  %a3_ptr = getelementptr <32 x bfloat>, ptr %a_packed, i64 %a_idx3

  %w_base = shl i64 %kp, 1
  %w_idx1 = or disjoint i64 %w_base, 1
  %w0_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %w_base
  %w1_ptr = getelementptr <32 x bfloat>, ptr %w_packed, i64 %w_idx1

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
