"""Extract and check the single matched W3b contrast. Runs offline, standard library only.

Use the first completed statistics block. The final gem5 dump also contains
post-ROI checks. Never add the two dumps or both views of the same counters.
"""
import argparse
import configparser
import hashlib
import json
import re
from pathlib import Path

HERE=Path(__file__).resolve().parent
P93=HERE.parent/"p93"
FILES=("launch.json","config.ini","guest.bin","summary.json","stats.txt")
WIN=dict(rows=32,pos=128,p_layers=4,d_layers=28,batch=2,kv_sum=2562,budget_us=52500)
ARGS="32 2 1536 128 8 1 fused 1 15032385536 52500 24 4 28 1024,1536".split()
D,F,KV=3584,18944,512
WEIGHTS=D*(2*D+2*KV+3*F)
MAC_D=28*(2*WEIGHTS+2*D*WIN["kv_sum"])
MAC_P=4*32*WEIGHTS
GEM5_FREQ=10**12

def check(ok,what):
    if not ok:
        raise ValueError(what)

def read(p):
    return json.loads(p.read_bytes())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def guest(path,prefix):
    lines=[x[len(prefix):] for x in path.read_text(encoding="utf8").splitlines() if x.startswith(prefix)]
    check(len(lines)==1,str(path))
    return json.loads(lines[0])

def hardware(path):
    text=path.read_text(encoding="utf8")
    ini=configparser.RawConfigParser(strict=True)
    ini.optionxform=str
    ini.read_string(text)
    check(ini["board"]["mem_ranges"]=="0:34359738368" and ini["board.clk_domain"]["clock"]=="500",
          "expected 32 GiB and 2 GHz")
    for i in range(9):
        check(ini[f"board.processor.cores{i}.core"]["type"]=="BaseO3CPU","not 9 O3 cores")
        check(ini[f"board.cache_hierarchy.l2caches{i}"]["size"]=="524288","not private 512 KiB L2")
    for i in range(4):
        dram=ini[f"board.memory.mem_ctrl{i}.dram"]
        check([dram[k] for k in ("ranks_per_channel","bank_groups_per_rank","banks_per_rank",
                                  "pim_granularity","pim_quantum_divisor")]==["2","8","32","rank","8"],
              "DRAM configuration")
    # The only allowed differences are in the guest Process section. Validate
    # its command and argument vector separately before excluding it from the hash.
    proc=ini["board.processor.cores0.core.workload"]
    cmd=proc["cmd"].split()
    check(cmd[0]==proc["executable"] and cmd[2:]==ARGS,"guest executable / shape")
    for key in ("cmd","cwd","errout","executable","output"):
        del proc[key]
    return hashlib.sha256(json.dumps({k:dict(ini[k]) for k in ini},sort_keys=True).encode()).hexdigest(),cmd

def counters(path):
    roi=path.read_text(encoding="utf8").partition("---------- Begin Simulation Statistics ----------")[2]
    roi,sep,_=roi.partition("---------- End Simulation Statistics")
    check(sep and "Begin Simulation Statistics" not in roi,"first ROI missing or incomplete")
    def field(key):
        values=re.findall("^"+re.escape(key)+r"\s+(\d+)\s",roi,re.M)
        check(len(values)==1,f"missing or duplicated {key}")
        return int(values[0])
    def matrix(key):
        return [field(f"board.processor.cores{i}.core.commitStats0.committedInstType::{key}")
                for i in range(9)]
    def dram(key):
        return sum(field(f"board.memory.mem_ctrl{i}.dram.{key}") for i in range(4))
    def door(key):
        return field("board.cache_hierarchy.pim_doorbell."+key)
    check(field("simFreq")==GEM5_FREQ,"unexpected gem5 tick frequency")
    return dict(roi_ticks=field("simTicks"),matrix_op_per_core=matrix("MatrixOP"),
                matrix_mov_per_core=matrix("MatrixMov"),pim_macs=dram("pimMacOps"),
                host_read_bytes=dram("bytesRead::total"),host_write_bytes=dram("bytesWritten::total"),
                refresh_misses=dram("pimRefreshDeadlineMisses"),commands=door("pimRingCommands"),
                detailed_commands=door("pimDetailedCommands"),pim_internal_bytes=door("pimBurstBytes"),
                publications=door("pimKvPublications"),kv_visible_bytes=door("pimKvVisibleBytes"))

def load_run(folder,machine,frozen,case,control=None):
    host=control is None
    files={s:sha(folder/s) for s in FILES}
    if not host:
        check(control["sha256"]==files,"a P93 raw input changed")
    launch=read(folder/"launch.json")
    summ=read(folder/"summary.json")
    check(launch["freeze_sha256"]==frozen and launch["case"]==case and case["window"]==WIN,"frozen case")
    hw,cmd=hardware(folder/"config.ini")
    args=["host08x",*ARGS] if host else case["args"]
    check(cmd[1:]==args==summ["guest_args"],"different workload")
    check(launch["command"][4:]==machine["mapping"]+cmd,"mapping or guest mismatch")
    check(summ["dram"]=="ddr5_4ch" and summ["placement"]=="shared_ddr" and
          summ["addressed_pim"] and summ["private_l2"] and summ["num_cores"]==9 and
          summ["pim_window_pa"]==18<<30 and summ["pim_window_bytes"]==14<<30 and
          summ["weight_alias_va"]==0x3000000000 and summ["pim_cacheable_io"],"SE machine")
    g=guest(folder/"guest.bin","HOST_JSON " if host else "ACE_TP_JSON ")
    for k,v in dict(m=32,b=2,s_kv=1536,pos_offset=128,p_begin=24,p_count=4,d_count=28,
                    independent_decode_requests=2,input_kv=[1024,1536],sink=0.5).items():
        check(g[k]==v,f"guest shape or result {k}")
    ct=counters(folder/"stats.txt")
    check(ct["roi_ticks"]==summ["roi_end_tick"]-summ["roi_begin_tick"] and
          ct["roi_ticks"]/1e6==summ["roi_us"],"ROI boundaries")
    check(ct["host_read_bytes"]==summ["roi_metrics"]["dram_read_bytes_total"] and
          ct["host_write_bytes"]==summ["roi_metrics"]["dram_write_bytes_total"],"host bytes")
    check(ct["commands"]==ct["detailed_commands"]==summ["ring_counters"]["pimRingCommands"],
          "PIM command counters")
    check(ct["refresh_misses"]==0,"missed DRAM refresh deadline")
    if host:
        check(launch["se_sha256"]==machine["se_sha256"] and
              launch["simulator_sha256"]==machine["simulator_sha256"],"simulator mismatch")
        check(g["backend"]=="libxsmm-ace1" and g["mode"]=="decode_then_prefill" and
              g["workers"]==8 and g["coordinators"]==1 and g["dec_physical_rows"]==16,"host path")
        check(g["first_weight_byte"]==769536 and g["weight_bytes"]==2*28*WEIGHTS,"weight allocation")
        check(g["p_appends"]==128 and g["d_appends"]==56 and g["checked_outputs"]==34*D
              and g["verified"],"host residuals or KV appends")
        check(not any(ct[x] for x in ("pim_macs","commands","pim_internal_bytes","publications",
                                     "kv_visible_bytes")),"host path executed PIM")
        # Each BF16 outer product covers 16 output channels and 2 K elements.
        # The two real Decode rows have one physical tile. Prefill has two.
        per_worker=(28+4*2)*WEIGHTS//32//8
        check(sorted(ct["matrix_op_per_core"])==[0]+8*[per_worker],"8-way LIBXSMM instruction count")
        d_ticks=g["decode_end_ticks"]
    else:
        check(g["corun"]["window"]==WIN and g["dec_batches"]==1 and g["commands"]==644,"P93 guest")
        check(ct["pim_macs"]==MAC_D and ct["commands"]==28*(7+2*2*4),"PIM Decode work")
        check(ct["publications"]==56 and ct["kv_visible_bytes"]==56*KV*4,"Decode KV visibility")
        check(sum(ct["matrix_op_per_core"])*512==MAC_P,"ACE Prefill work")
        check(g["p_layers_us"]==control["p_layers_us"],"timeline drift")
        for key in ("matrix_op_per_core","matrix_mov_per_core","pim_macs","host_read_bytes","host_write_bytes"):
            check(ct[key]==control[key],f"P93 {key}")
        d_ticks=g["corun"]["decode_end_ticks"]
        check(control["roi_us"]==summ["roi_us"] and control["decode_end_us"]==d_ticks/1e6,
              "P93 timing drift")
    check(0<d_ticks<=ct["roi_ticks"],"Decode clock")
    return dict(policy="host_libxsmm" if host else control["policy"],job=launch["job"],
                roi_us=ct["roi_ticks"]/1e6,decode_end_us=d_ticks/1e6,decode_end_ticks=d_ticks,
                budget_met=d_ticks<=WIN["budget_us"]*10**6,config_sha256=hw,sha256=files,**ct)

def compare(base,joint):
    b,t=base["roi_ticks"],joint["roi_ticks"]
    d0,d1=base["decode_end_ticks"],joint["decode_end_ticks"]
    return dict(speedup=b/t,reduction_pct=100*(b-t)/b,saved_ms=(b-t)/1e9,
                decode_speedup=d0/d1,decode_change_ms=(d1-d0)/1e9,
                host_reads_saved_mib=(base["host_read_bytes"]-joint["host_read_bytes"])/2**20)

def collect(reference,host=None,p93=P93):
    freeze=p93/"frozen/freeze.json"
    m=read(freeze)
    fsha=sha(freeze)
    eva=read(p93/"results/evaluation.json")
    check(fsha==eva["freeze_sha256"] and m["expected_pim"]["pim_macs"]==MAC_D,"P93 freeze / MACs")
    runs={}
    for case in m["cases"][6:9]:
        name=case["name"]
        r=load_run(reference/name,m,fsha,case,eva["runs"][name])
        runs[r["policy"]]=r
    check(list(runs)==["sequential","joint_2a","joint"],"W3b policies")
    if host is not None:
        r=load_run(host,m,fsha,m["cases"][8])
        runs={r["policy"]:r,**runs}
    check(len({v["config_sha256"] for v in runs.values()})==1,"different gem5 hardware")
    joint=runs["joint"]
    return dict(window=WIN,components=dict(prefill_start_layer=24,initial_kv=[1024,1536],
                projection_weight_bytes=2*WEIGHTS*28,logical_prefill_projection_macs=MAC_P,
                logical_decode_projection_and_attention_macs=MAC_D,zero_timing=True),
                freeze_sha256=fsha,simulator_sha256=m["simulator_sha256"],se_sha256=m["se_sha256"],
                runs=runs,relative_to={key:compare(value,joint) for key,value in runs.items() if key!="joint"},
                joint_budget_margin_ms=(WIN["budget_us"]*10**6-joint["decode_end_ticks"])/1e9)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("reference_runs",type=Path,help="eval_5c/runs from the P93 evaluation")
    ap.add_argument("--p93",type=Path,default=P93,help="directory containing frozen/ and results/")
    mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--host",type=Path,help="xsmm16/w3b")
    mode.add_argument("--controls-only",action="store_true",help="verify existing 06, 07, 08 only")
    args=ap.parse_args()
    print(json.dumps(collect(args.reference_runs,args.host,args.p93),indent=2))
