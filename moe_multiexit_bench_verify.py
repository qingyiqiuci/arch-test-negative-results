"""Lead verification for moe_multiexit_bench.json (clean exclusive run 20:07-20:10).
CPU-only; checks meta, correctness, wall/event invariants and headline ratios.
"""
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
d = json.load(open(HERE / "moe_multiexit_bench.json", encoding="utf-8"))
m = d["meta"]; a = m["aggregate"]
checks = []
def ck(name, cond, detail=None):
    checks.append({"name": name, "pass": bool(cond), "detail": detail})
    print(("PASS  " if cond else "FAIL  ") + name + (f" | {detail}" if detail is not None else ""))

ck("meta: shared_gpu=False", m.get("shared_gpu") is False, m.get("shared_gpu"))
ck("meta: no other work / cpu cotenancy", m.get("other_work_seen") in ([], None) and m.get("cpu_cotenancy_seen") in ([], None), (m.get("other_work_seen"), m.get("cpu_cotenancy_seen")))
ck("config: 3 seeds 0/1/2", m["config"].get("seeds") == [0, 1, 2], m["config"].get("seeds"))
ck("config: H=7", m.get("hops") == 7 and m["config"].get("hops") == 7, m.get("hops"))
ck("config: n_by_b 32/1024/2048", m["config"].get("n_by_b") == {"1": 32, "32": 1024, "128": 2048}, m["config"].get("n_by_b"))

# correctness gates
all_ok = True; details = []
for var, meths in a["correctness"].items():
    for meth, r in meths.items():
        if meth in ("het_serial", "hom_serial", "dense_het_serial"):
            continue
        ok = bool(r.get("pass_all_seeds")) and bool(r.get("pass_all_seeds_logits")) and r.get("max_abs_diff_worst", 1) < 1e-3 and r.get("argmax_agree_min", 0) == 1.0
        all_ok &= ok; details.append((var, meth, r.get("max_abs_diff_worst"), r.get("argmax_agree_min")))
ck("correctness: all non-serial methods pass (max|d|<1e-3, argmax 1.0)", all_ok, details)

wall = a["wall"]; ev = a["event"]
# wall ms/seq clean numbers
w = lambda B, k: wall[B][k]["mean"]
ck("wall B1: moe1_het serial=25.41", abs(w("B1", "het_serial") - 25.4082) < 0.02, w("B1", "het_serial"))
ck("wall B1: moe1_het fused=16.99 (0.67x serial)", abs(w("B1", "het_fused_batch") - 16.993) < 0.02 and abs(w("B1", "het_fused_batch") / w("B1", "het_serial") - 0.669) < 0.01, w("B1", "het_fused_batch"))
ck("wall B32: fused/serial=0.67x", abs(w("B32", "het_fused_batch") / w("B32", "het_serial") - 0.670) < 0.02, w("B32", "het_fused_batch") / w("B32", "het_serial"))
ck("wall B128: fused/serial=0.67x", abs(w("B128", "het_fused_batch") / w("B128", "het_serial") - 0.667) < 0.02, w("B128", "het_fused_batch") / w("B128", "het_serial"))
ck("wall B1: hom_batched=17.28, moe1 fused/hom=0.983", abs(w("B1", "hom_batched") - 17.2804) < 0.02 and abs(w("B1", "het_fused_batch") / w("B1", "hom_batched") - 0.983) < 0.01, w("B1", "hom_batched"))
ck("wall B32/B128: fused vs hom_batched 0.95-1.03x", 0.94 < w("B32", "het_fused_batch") / w("B32", "hom_batched") < 1.04 and 0.94 < w("B128", "het_fused_batch") / w("B128", "hom_batched") < 1.04,
   (w("B32", "het_fused_batch") / w("B32", "hom_batched"), w("B128", "het_fused_batch") / w("B128", "hom_batched")))
ck("wall: MoE fused is 2.1-2.5x slower than dense_het fused", 2.0 < w("B1", "het_fused_batch") / w("B1", "dense_het_fused_batch") < 2.3 and 2.0 < w("B32", "het_fused_batch") / w("B32", "dense_het_fused_batch") < 2.5 and 2.2 < w("B128", "het_fused_batch") / w("B128", "dense_het_fused_batch") < 2.7,
   tuple(round(w(B, "het_fused_batch") / w(B, "dense_het_fused_batch"), 2) for B in ["B1", "B32", "B128"]))
ck("wall: stream/serial ~1.0 all B (no stream gain)", all(0.98 <= w(B, "het_stream") / w(B, "het_serial") <= 1.02 for B in ["B1", "B32", "B128"]),
   tuple(round(w(B, "het_stream") / w(B, "het_serial"), 3) for B in ["B1", "B32", "B128"]))
ck("wall: dense stream/serial all >0.90 (R5 no gain)", all(w(B, "dense_het_stream") / w(B, "dense_het_serial") > 0.90 for B in ["B1", "B32", "B128"]),
   tuple(round(w(B, "dense_het_stream") / w(B, "dense_het_serial"), 3) for B in ["B1", "B32", "B128"]))

# event ratios: fused vs hom_batched (early output only), stream vs serial no early gain
for B in ["B1", "B32", "B128"]:
    e = ev[B]; ts = lambda k: e[k]["t_speak_ms"]["mean"]; ta = lambda k: e[k]["t_act_ms"]["mean"]; tt = lambda k: e[k]["t_all_ms"]["mean"]
    r_s = ts("het_fused_batch") / ts("hom_batched"); r_a = ta("het_fused_batch") / ta("hom_batched"); r_all = tt("het_fused_batch") / tt("hom_batched")
    ck(f"event {B}: fused vs hom_batched T_speak .47-.49", 0.46 <= r_s <= 0.50, r_s)
    ck(f"event {B}: fused vs hom_batched T_act .64-.68", 0.63 <= r_a <= 0.69, r_a)
    ck(f"event {B}: fused vs hom_batched T_all ~1.0-1.04", 0.99 <= r_all <= 1.05, r_all)
    st = [ts("het_stream") / ts("het_serial"), ta("het_stream") / ta("het_serial"), tt("het_stream") / tt("het_serial")]
    ck(f"event {B}: stream vs serial no <=0.90 gain", all(x > 0.90 for x in st), [round(x, 3) for x in st])
# B1 exact absolute events
ck("event B1: moe1 fused T_speak=9.01, T_act=12.37, T_think=19.25", abs(ev["B1"]["het_fused_batch"]["t_speak_ms"]["mean"] - 9.0083) < 0.05 and abs(ev["B1"]["het_fused_batch"]["t_act_ms"]["mean"] - 12.368) < 0.05 and abs(ev["B1"]["het_fused_batch"]["t_think_ms"]["mean"] - 19.2526) < 0.05)
ck("event B1: hom_batched T_speak=19.22", abs(ev["B1"]["hom_batched"]["t_speak_ms"]["mean"] - 19.22) < 0.05, ev["B1"]["hom_batched"]["t_speak_ms"]["mean"])
# action window & tool simulation label
ck("B1 fused action window T_think-T_act ~6.9ms", abs((ev["B1"]["het_fused_batch"]["t_think_ms"]["mean"] - ev["B1"]["het_fused_batch"]["t_act_ms"]["mean"]) - 6.885) < 0.1, ev["B1"]["het_fused_batch"]["t_think_ms"]["mean"] - ev["B1"]["het_fused_batch"]["t_act_ms"]["mean"])

npass = sum(c["pass"] for c in checks)
print(f"\nSUMMARY {npass}/{len(checks)} PASS")
out = {"n_checks": len(checks), "n_pass": npass, "all_pass": npass == len(checks), "checks": checks}
json.dump(out, open(HERE / "moe_multiexit_bench_verify.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
sys.exit(0 if npass == len(checks) else 1)
