; ACE-BSR BF16 GEMM smoke kernel (M=16 x N=64), with four output panels processed serially.
; Uses exact LLVM 24 (PR #208408) ACEv1 intrinsics (`top2bf16ps` + `tilemovrow`).
; Computes C[16, 64] = A_dense[16, K] * W_bsr[64, K]^T over non-zero 64-Byte (16x2) sub-blocks.

target triple = "x86_64-unknown-linux-gnu"

declare x86_amx @llvm.x86.acev1.tilezero.internal(i16, i16)
declare x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16, i16, x86_amx, <32 x bfloat>, <32 x bfloat>)
declare <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16, i16, x86_amx, i32)

; void ace_bsr_1x4_bf16_kernel(
;   ptr %a_pairs,       // [K/2][32 x bf16] (each k_pair is 64B aligned)
;   ptr %block_ptr,     // uint32_t [5] for 4 output N-blocks (each 16 cols -> total N=64)
;   ptr %k_pair_idx,    // uint16_t [nnz_blocks]
;   ptr %w_values,      // [nnz_blocks][32 x bf16] (each non-zero 16x2 sub-block = 64B)
;   ptr %c_out,         // float [16][64] row-major output
;   i64 %ldc_elems      // output row stride in floats (64)
; )
define void @ace_bsr_1x4_bf16_kernel(ptr noalias %a_pairs,
                                     ptr noalias %block_ptr,
                                     ptr noalias %k_pair_idx,
                                     ptr noalias %w_values,
                                     ptr noalias %c_out,
                                     i64 %ldc_elems) {
entry:
  br label %nblock_loop

nblock_loop:
  %nb = phi i64 [0, %entry], [%nb_next, %nblock_done]
  %p_start_ptr = getelementptr i32, ptr %block_ptr, i64 %nb
  %nb_plus_1 = add nuw i64 %nb, 1
  %p_end_ptr = getelementptr i32, ptr %block_ptr, i64 %nb_plus_1
  %p_start32 = load i32, ptr %p_start_ptr, align 4
  %p_end32 = load i32, ptr %p_end_ptr, align 4
  %p_start = zext i32 %p_start32 to i64
  %p_end = zext i32 %p_end32 to i64
  %zero_tile = call x86_amx @llvm.x86.acev1.tilezero.internal(i16 16, i16 64)
  %has_nz = icmp ult i64 %p_start, %p_end
  br i1 %has_nz, label %nz_loop, label %store_init

nz_loop:
  %p = phi i64 [%p_start, %nblock_loop], [%p_next, %nz_loop]
  %acc = phi x86_amx [%zero_tile, %nblock_loop], [%acc_next, %nz_loop]
  %kp_ptr = getelementptr i16, ptr %k_pair_idx, i64 %p
  %kp16 = load i16, ptr %kp_ptr, align 2
  %kp = zext i16 %kp16 to i64
  %a_ptr = getelementptr <32 x bfloat>, ptr %a_pairs, i64 %kp
  %w_ptr = getelementptr <32 x bfloat>, ptr %w_values, i64 %p
  %a_vec = load <32 x bfloat>, ptr %a_ptr, align 64
  %w_vec = load <32 x bfloat>, ptr %w_ptr, align 64
  %acc_next = call x86_amx @llvm.x86.acev1.top2bf16ps.internal(i16 16, i16 64, x86_amx %acc, <32 x bfloat> %a_vec, <32 x bfloat> %w_vec)
  %p_next = add nuw i64 %p, 1
  %more_nz = icmp ult i64 %p_next, %p_end
  br i1 %more_nz, label %nz_loop, label %store_init

store_init:
  %final_tile = phi x86_amx [%zero_tile, %nblock_loop], [%acc_next, %nz_loop]
  %col_base = shl i64 %nb, 4
  br label %row_store

row_store:
  %r = phi i64 [0, %store_init], [%r_next, %row_store]
  %r32 = trunc i64 %r to i32
  %row_i32 = call <16 x i32> @llvm.x86.acev1.tilemovrowextract.internal(i16 16, i16 64, x86_amx %final_tile, i32 %r32)
  %row_off = mul i64 %r, %ldc_elems
  %out_idx = add i64 %row_off, %col_base
  %dst_ptr = getelementptr float, ptr %c_out, i64 %out_idx
  store <16 x i32> %row_i32, ptr %dst_ptr, align 64
  %r_next = add nuw i64 %r, 1
  %more_rows = icmp ult i64 %r_next, 16
  br i1 %more_rows, label %row_store, label %nblock_done

nblock_done:
  %nb_next = add nuw i64 %nb, 1
  %more_nb = icmp ult i64 %nb_next, 4
  br i1 %more_nb, label %nblock_loop, label %exit

exit:
  ret void
}
