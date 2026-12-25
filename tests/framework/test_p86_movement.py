"""P86 loop work stays separate from DRAM counters and the logical-only policy."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"python"), str(ROOT/"experiments/placement")]
import p82_episode_replay as ep
from ace_compiler.framework import OPT, build
from ace_compiler.movement import ANCHOR, loop_work, movement_profile
from ace_compiler.stage_profile import (build_compiled_stage_profile,
                                        emit_stage_profile_header, projection_movement)
from ace_compiler.weights import normalize_config

CFG = normalize_config(json.loads((ROOT/"models/qwen2.5-7b.json").read_text()))
OPTIONS = dict(tp=4, ffn_tp=8, prefill_threads=8)


class LoopWorkTests(unittest.TestCase):
    def test_m16_q_counts(self):
        q = dict(shape_m=16, shape_n=896, shape_k=3584, apack_repacks=4,
                 k_splits=2, tile_n_blocks=2)
        c = projection_movement(q)
        self.assertEqual(c, dict(a_scan_bytes=458752, a_extra_bytes=344064,
                                 partial_c_bytes=114688, packed_store_bytes=458752, weight_streams=1))
        self.assertEqual(loop_work(6598144, c), 7400960)
        self.assertEqual(projection_movement(dict(q,tile_n_blocks=8))["weight_streams"], 4)
        for change in (dict(k_splits=-1),dict(apack_repacks=True),dict(tile_n_blocks=3)):
            with self.assertRaises(ValueError):
                projection_movement(dict(q, **change))

    def test_incomplete_or_incompatible(self):
        with self.assertRaises(ValueError):
            build_compiled_stage_profile(CFG, **OPTIONS, include_movement=True)
        with self.assertRaises(ValueError):
            movement_profile(build_compiled_stage_profile(CFG, **OPTIONS))
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError,"movement timing"):
                build(ROOT/"models/qwen2.5-7b.json", None, Path(td)/"bad",
                      tensor_parallel=4, ffn_tensor_parallel=8, placement="shared",
                      tensor_group_panels=True, tensor_movement_timing=True)


@unittest.skipUnless(OPT.exists(), "requires ace-opt")
class LiveMovementTests(unittest.TestCase):
    def test_strict_metadata(self):
        ir = ep.load_or_compile_mlir_variants(CFG)
        for broken in ({16:ir[16]}, {**ir,16:ir[16].replace("ace.apack_repacks","ace.unknown",1)},
                       {**ir,16:re.sub(r"ace.k_splits = [0-9]+","ace.k_splits = 99",ir[16],count=1)}):
            with self.assertRaises(ValueError):
                build_compiled_stage_profile(CFG,**OPTIONS,mlir_variants=broken,include_movement=True)

    def test_anchor_and_separation(self):
        for n in (0,256):
            ir = ep.load_or_compile_mlir_variants(CFG, n_block=n)
            prof = build_compiled_stage_profile(CFG,**OPTIONS,mlir_variants=ir,include_movement=True)
            new = movement_profile(prof)
            self.assertEqual((prof["version"],new["version"]),(2,3))
            b = new["buckets"][2]["stages"]
            self.assertEqual(sum(s["movement"]["a_extra_bytes"] for s in b.values()),
                             int(98.3125*2**20) if n else 0)
            for k,s in b.items():
                if n:
                    self.assertEqual(s["time_work"], ANCHOR[k][0])
                for fld in ("dram_read_bytes","dram_write_bytes","logical_read_bytes","logical_write_bytes"):
                    self.assertEqual(s[fld],prof["buckets"][2]["stages"][k][fld])
            self.assertEqual(b["attn_kv"]["movement"]["partial_c_bytes"],0)

    @unittest.skipUnless(shutil.which("gcc") and shutil.which("g++"), "requires C and C++")
    def test_runtime_parity(self):
        ir = ep.load_or_compile_mlir_variants(CFG, n_block=0)
        prof = movement_profile(build_compiled_stage_profile(
            CFG, **OPTIONS, mlir_variants=ir, include_movement=True))
        src = r"""
#include "stage_profile.h"
#include <stdio.h>
int main(void) {
    const ace_compiled_model_profile_t *p = &ace_compiled_stage_profile;
    ace_hw_stage_calib_t c = ace_default_hw_stage_calib();
    for(unsigned i = 0; i < 3; ++i) {
        const ace_stage_byte_desc_t *ffn = &p->buckets[i].stages[ACE_STAGE_FFN];
        if (ace_stage_time_work(p,ffn,1) != (double)(ffn->logical_read_bytes+ffn->logical_write_bytes)) return 1;
        const unsigned m = 16u << i;
        ace_joint_epoch_pred_t x = ace_profile_predict_joint_epoch_us(p,&c,m,448,4,28,2,2562,1,0);
        ace_joint_action_t a = ace_profile_select_k_runtime(p,&c,m,448,8,28,2,2562,0.,0.,106000.,320000.,0,1,0);
        printf("%.12f %.12f %u\n",x.prefill_clean_us,x.roi_us,a.k_slice_layers);
    }
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            (t/"stage_profile.h").write_text(emit_stage_profile_header(prof))
            (t/"probe.c").write_text(src)
            opts = ["-I",ROOT/"include","-Wall","-Wextra","-Werror",t/"probe.c"]
            subprocess.run(["g++","-std=c++20","-fsyntax-only",*opts],check=True)
            subprocess.run(["gcc","-std=c11",*opts,"-lm","-o",t/"probe"],check=True)
            rows = subprocess.check_output([t/"probe"],text=True).splitlines()
        from p83_independent import predict, choose
        for m,line in zip((16,32,64),rows,strict=True):
            clean, roi, k = line.split()
            d = ep.profile_from_compiler_descriptors(prof,dict(valid=m,pos=448,p_layers=4,d_layers=28,
                                                              batch=2,input_kv=[1280,1280]))
            preds = predict(prof,None,m,448,(1280,1280))
            self.assertAlmostEqual(float(clean), d.prefill_layer_us*4, places=5)
            self.assertAlmostEqual(float(roi), preds[4][0], places=5)
            self.assertEqual(int(k), choose(preds,106))


if __name__ == "__main__":
    unittest.main()
