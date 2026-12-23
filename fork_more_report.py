"""Generate markdown tables for fork_more.md from fork_more_*.json (+ existing references)."""
import json, sys
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    p = HERE / name
    if not p.exists():
        return None
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception as e:
        return {"__error__": str(e)}


def ms(v, d=4):
    if isinstance(v, dict):
        return f"{v['mean']:.{d}f}±{v['sd']:.{d}f}"
    return f"{v:.{d}f}"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def f1_section(d):
    if not d or "aggregate" not in d:
        return "## F1\n\n(no data yet)\n"
    agg = d["aggregate"]; Bs = [b for b in ["B1", "B32", "B128", "B512"] if any(b in g["timing"] for g in agg["by_group"].values())]
    L = ["## F1 full 公平对照（wall-clock，ms/seq，3 seeds 均值±sd）", ""]
    order = ["full_serial", "full_batched", "full_compiled", "full_batched_compiled", "lora_serial", "lora_batched", "lora_compiled", "lora_batched_compiled"]
    for R in (6, 8):
        fg = agg["by_group"].get(f"full_R{R}"); lg = agg["by_group"].get(f"lora_R{R}")
        if not fg or not lg:
            continue
        L.append(f"### R={R}")
        L.append("")
        rows = []
        for m in order:
            if m in fg["timing"][Bs[0]]:
                rows.append([m + " (full)"] + [ms(fg["timing"][b][m]) for b in Bs])
            elif m in lg["timing"][Bs[0]]:
                rows.append([m + " (LoRA)"] + [ms(lg["timing"][b][m]) for b in Bs])
        L.append(table(["方法"] + Bs, rows))
        L.append("")
        v = agg["verdict"].get(f"R{R}", {})
        if v:
            rows = []
            for b in Bs:
                x = v["per_B"][b]
                rows.append([b, x["best_full"], f"{x['best_full_ms']:.4f}", f"{x['lora_batched_ms']:.4f}",
                             f"{x['ratio_lora_batched_over_best_full']:.3f}", f"{x['ratio_best_full_over_lora_batched']:.3f}",
                             f"{x['speedup_best_full_vs_full_serial']:.3f}", f"{x['speedup_lora_batched_vs_full_serial']:.3f}", x["label"]])
            L.append(table(["B", "best_full", "best_full ms", "lora_batched ms", "lora_batched/best_full", "best_full/lora_batched", "full_serial/best_full", "full_serial/lora_batched", "判读"], rows))
            L.append("")
            L.append(f"- 总判读: `{v.get('overall_B1_32_128')}` (LoRA优势 B 数 {v.get('n_LoRA_advantage')}, 反转 B 数 {v.get('n_reversal')})")
            L.append("")
            # same-level comparisons (a)-(d)
            rows = []
            for b in Bs:
                ft = fg["timing"][b]; lt = lg["timing"][b]
                def gm(d, m, key="mean"):
                    return d[m][key] if m in d else float("nan")
                fb = gm(ft, "full_batched"); fbc = gm(ft, "full_batched_compiled"); fc = gm(ft, "full_compiled")
                lb = gm(lt, "lora_batched"); lbc = gm(lt, "lora_batched_compiled"); lc = gm(lt, "lora_compiled")
                best_f = min(gm(ft, m) for m in ("full_serial", "full_batched", "full_compiled", "full_batched_compiled") if m in ft)
                best_l = min(gm(lt, m) for m in ("lora_serial", "lora_batched", "lora_compiled", "lora_batched_compiled") if m in lt)
                rows.append([b, f"{fb:.4f}", f"{lb:.4f}", f"{fb/lb:.2f}×", f"{fbc:.4f}", f"{lbc:.4f}", f"{fbc/lbc:.2f}×", f"{fc:.4f}", f"{lbc:.4f}", f"{fc/lbc:.2f}×", f"{best_f:.4f}", f"{best_l:.4f}", f"{best_f/best_l:.2f}×"])
            L.append("同层级对照（比值 = full / lora；>1 表示 full 更快）：")
            L.append("")
            L.append(table(["B", "full_batched", "lora_batched", "(a) full_b/lora_b", "full_batched_compiled", "lora_batched_compiled", "(b) full_bc/lora_bc", "full_compiled", "lora_batched_compiled", "(d) full_c/lora_bc", "best full", "best lora", "(c) best full/best lora"], rows))
            L.append("")
            # per-seed spread for the key methods
            rows = []
            for b in Bs:
                x = []
                for g in (fg, lg):
                    for m in ("full_batched_compiled", "full_compiled", "lora_batched", "lora_batched_compiled"):
                        if m in g["timing"][b]:
                            vals = g["timing"][b][m]["per_seed"]
                            x.append(f"{m}:[{', '.join(f'{v:.4f}' for v in vals)}]")
                rows.append([b] + x)
            L.append("逐 seed 值（用于检查异常值；顺序 seeds 0,1,2）：")
            L.append("")
            L.append(table(["B", "full_batched_compiled", "full_compiled", "lora_batched", "lora_batched_compiled"], rows))
            L.append("")
        # correctness
        rows = []
        for m in order:
            for g, nm in ((fg, "full"), (lg, "LoRA")):
                if m in g["timing"][Bs[0]]:
                    rows.append([nm, m, f"{g['compile_seconds'].get(m, 0.0):.1f}", f"{g['max_abs_diff'].get(m, float('nan')):.2e}"])
        L.append(table(["variant", "方法", "compile 首次秒", "max abs logit diff vs serial"], rows))
        L.append("")
    L.append("checkpoint 质量（#4d 同 checkpoint）：" + "; ".join(
        f"{k}: macro {ms(g['acc']['macro'])}, think {ms(g['acc']['think'])}" for k, g in agg["by_group"].items()))
    L.append("")
    return "\n".join(L)


def f2_section(d, title, anchored=False):
    if not d or "verdict" not in d or not d.get("verdict"):
        return f"## {title}\n\n(no data yet)\n"
    L = [f"## {title}", ""]
    for variant in d["verdict"]:
        fc = d.get("four_class", {}).get(variant, {}).get("agg")
        L.append(f"### {variant.upper()}")
        L.append("")
        if fc:
            L.append("4 类 #4d 模型基线（3 seeds 均值±sd）：macro4 " + ms(fc["macro4"]["macro4"]) + "；act4 " + ms(fc["macro4"]["act4_acc"]) + "；act ECE raw " + ms(fc["macro4"]["ece_act4"]) + " cal " + ms(fc["macro4"]["ece_act4_cal"]) + "；T_act " + ms(fc["macro4"]["T_act"], 3))
            L.append("")
            rows = []
            for r in ("5", "10"):
                if f"r{r}_policies" not in fc:
                    continue
                for pol, nm in (("always_act", "always act"), ("raw_bayes", "raw Bayes 阈值"), ("cal_bayes", "calibrated Bayes 阈值"), ("val_opt_cal", "val 选阈值(cal)")):
                    if pol in fc[f"r{r}_policies"]:
                        p = fc[f"r{r}_policies"][pol]
                        rows.append([f"{r}:1", nm, f"{p['expected_cost']['mean']:.4f}±{p['expected_cost']['sd']:.4f}", f"{p['coverage']['mean']:.3f}", f"{p['selective_err']['mean']:.4f}"])
                g = fc[f"r{r}_frozen_gate"]
                rows.append([f"{r}:1", "冻结 gate", f"{g['expected_cost']['mean']:.4f}±{g['expected_cost']['sd']:.4f}", f"{g['coverage']['mean']:.3f}", f"{g['selective_err']['mean']:.4f}"])
            e2e = d.get("e2e_gate_ref", {})
            for r in ("5", "10"):
                er = e2e.get(f"r{r}", {}).get("aggregate", {}).get(variant)
                if er:
                    rows.append([f"{r}:1", "端到端 gate 微调", f"{er['gate_cost']['mean']:.4f}±{er['gate_cost']['sd']:.4f}", f"{er['gate_coverage']['mean']:.3f}", f"{er['gate_err']['mean']:.4f}"])
            if rows:
                L.append(table(["c_wrong:c_abstain", "4 类基线策略", "expected_cost", "coverage", "selective_err"], rows))
                L.append("")
        a5 = d.get("act5", {}).get(variant, {})
        rows = []
        for r in ("5", "10"):
            if f"r{r}" not in a5:
                continue
            a = a5[f"r{r}"]["agg"]
            rows.append([f"{r}:1", f"{a['expected_cost']['mean']:.4f}±{a['expected_cost']['sd']:.4f}", f"{a['coverage']['mean']:.3f}±{a['coverage']['sd']:.3f}", f"{a['selective_err']['mean']:.4f}", f"{a['act4_acc']['mean']:.4f}±{a['act4_acc']['sd']:.4f}", f"{a['decision_acc']['mean']:.4f}", f"{a['macro4']['mean']:.4f}±{a['macro4']['sd']:.4f}", f"{a['speak']['mean']:.4f}", f"{a['think']['mean']:.4f}", f"{a['abstain_rate']['mean']:.3f}", f"{a['ece_act4']['mean']:.4f}", f"{a['ece_5way']['mean']:.4f}", f"{a['abstain_on_err']['mean']:.3f}"])
        if rows:
            L.append("act5 模型（5 类 = 4 动作 + abstain，argmax 决策；3 seeds 均值±sd）：")
            L.append("")
            L.append(table(["c_wrong:c_abstain", "expected_cost", "coverage", "selective_err", "act4_acc", "decision_acc", "macro4", "speak", "think", "abstain_rate", "ECE(4类)", "ECE(5类)", "错误中弃权比例"], rows))
            L.append("")
        v = d["verdict"].get(variant, {})
        if v:
            L.append("预注册判读：")
            L.append("")
            rows = []
            for r, x in v.items():
                rows.append([r, f"{x['best_baseline_cost']:.4f} ({x['best_baseline_name']})", f"{x['act5_cost_mean']:.4f}±{x['act5_cost_sd']:.4f}", f"{x['abs_diff']:+.4f}", f"{x['rel_diff']*100:+.1f}%", f"{x['macro4_4class']:.4f}", f"{x['macro4_act5']:.4f}", "是" if x["macro_ok"] else "否", x["verdict"]])
            L.append(table(["r", "最佳基线 cost", "act5 cost", "绝对差", "相对差", "macro4(4类)", "macro4(act5)", "macro 未降", "判读"], rows))
            L.append("")
    return "\n".join(L)


def f1_recheck_section(f1, rc):
    """B=128 recheck for seeds 1,2 (short exclusive slot); replaces the transient outlier."""
    if not rc or not rc.get("runs"):
        return ""
    L = ["### F1 B=128 复测（seeds 1,2；7 轮；短独占 slot）与 clean 汇总", ""]
    rows = []
    clean = {}
    for r in rc["runs"]:
        t = r["timing"]["B128"]
        rows.append([f"{r['variant']}_R{r['R']}", f"s{r['seed']}"] + [f"{t[m]['median_ms_per_seq']:.4f}" for m in ("full_serial", "full_batched", "full_compiled", "full_batched_compiled", "lora_serial", "lora_batched", "lora_compiled", "lora_batched_compiled") if m in t])
        clean.setdefault(f"{r['variant']}_R{r['R']}", {})[r["seed"]] = {m: v["median_ms_per_seq"] for m, v in t.items()}
    L.append(table(["模型", "seed", "full_serial", "full_batched", "full_compiled", "full_batched_compiled", "lora_serial", "lora_batched", "lora_compiled", "lora_batched_compiled"], rows))
    L.append("")
    # clean mean: original seed0 + recheck seeds1,2
    if f1 and "aggregate" in f1:
        for key, g in f1["aggregate"]["by_group"].items():
            key2 = f"{g['variant']}_R{g['R']}"
            if key2 not in clean:
                continue
            clean[key2].setdefault(0, {})
            for m, v in g["timing"]["B128"].items():
                clean[key2][0][m] = v["per_seed"][0]
    rows = []
    for key in ("full_R6", "lora_R6", "full_R8", "lora_R8"):
        if key not in clean:
            continue
        all_methods = sorted({m for s in clean[key] for m in clean[key][s]})
        ms = {m: float(np.mean([clean[key][s][m] for s in sorted(clean[key])])) for m in all_methods}
        clean[key]["mean"] = ms
        def gm(m):
            return ms.get(m, float("nan"))
        if key.startswith("full"):
            rows.append([key, f"{gm('full_serial'):.4f}", f"{gm('full_batched'):.4f}", f"{gm('full_compiled'):.4f}", f"{gm('full_batched_compiled'):.4f}", "-", "-", "-", "-"])
        else:
            rows.append([key, "-", "-", "-", "-", f"{gm('lora_serial'):.4f}", f"{gm('lora_batched'):.4f}", f"{gm('lora_compiled'):.4f}", f"{gm('lora_batched_compiled'):.4f}"])
    L.append("clean B=128 均值（full 用原值；LoRA 的 seed1/2 用复测，seed0 用原值）：")
    L.append("")
    L.append(table(["模型", "full_serial", "full_batched", "full_compiled", "full_batched_compiled", "lora_serial", "lora_batched", "lora_compiled", "lora_batched_compiled"], rows))
    L.append("")
    if "full_R6" in clean and "lora_R6" in clean:
        rows = []
        for R in (6, 8):
            fk, lk = f"full_R{R}", f"lora_R{R}"
            if fk not in clean or lk not in clean or "mean" not in clean[fk]:
                continue
            fm, lm = clean[fk]["mean"], clean[lk]["mean"]
            bf = min(fm[m] for m in ("full_serial", "full_batched", "full_compiled", "full_batched_compiled"))
            bl = min(lm[m] for m in ("lora_serial", "lora_batched", "lora_compiled", "lora_batched_compiled"))
            rows.append([R, f"{fm['full_batched']:.4f}", f"{lm['lora_batched']:.4f}", f"{fm['full_batched']/lm['lora_batched']:.2f}×",
                         f"{fm['full_batched_compiled']:.4f}", f"{lm['lora_batched_compiled']:.4f}", f"{fm['full_batched_compiled']/lm['lora_batched_compiled']:.2f}×",
                         f"{fm['full_compiled']:.4f}", f"{lm['lora_batched_compiled']:.4f}", f"{fm['full_compiled']/lm['lora_batched_compiled']:.2f}×",
                         f"{bf:.4f}", f"{bl:.4f}", f"{bf/bl:.2f}×"])
        L.append("clean B=128 对照（比值 full/lora，>1 = full 更快）：")
        L.append("")
        L.append(table(["R", "full_batched", "lora_batched", "(a)", "full_batched_compiled", "lora_batched_compiled", "(b)", "full_compiled", "lora_batched_compiled", "(d)", "best full", "best lora", "(c)"], rows))
        L.append("")
    return "\n".join(L)


def f3_section(d):
    if not d or "aggregate" not in d:
        return "## F3\n\n(no data yet)\n"
    agg = d["aggregate"]; L = ["## F3 适配消融 / 补 seed", ""]
    a = agg.get("new", {})
    if a:
        L.append("### 新训练变体（#4d 配方：24k train, act=think, 1000 步, 3 seeds；均值±sd）")
        L.append("")
        rows = []
        for k in sorted(a, key=lambda x: (x.split("_R")[0], int(x.split("_R")[-1]))):
            x = a[k]
            rows.append([x["name"], x["R"], x["n_seeds"], f"{x['n_params']:,}", ms(x["speak"], 4), ms(x["think"], 4), ms(x["act"], 4), ms(x["macro"], 4), f"{x['train_seconds_mean']:.0f}"])
        L.append(table(["变体", "R", "n", "params", "speak", "think", "act", "macro", "训练秒(含当时负载)"], rows))
        L.append("")
    an = agg.get("anchors", {})
    if an:
        L.append("### #4d 锚点（同配方，3 seeds）")
        L.append("")
        rows = []
        for k in sorted(an):
            x = an[k]
            rows.append([x["name"], x["R"], f"{x['n_params']:,}", ms(x["speak"], 4), ms(x["think"], 4), ms(x["act"], 4), ms(x["macro"], 4), x["n_seeds"]])
        L.append(table(["锚点", "R", "params", "speak", "think", "act", "macro", "n"], rows))
        L.append("")
    leg = agg.get("legacy", {})
    if leg:
        L.append("### 旧配方补 seed（fork_exits：act=v0, 20k train, 1000 步, 3 seeds；与 #4d act=think 不可直接横比）")
        L.append("")
        rows = []
        for k in sorted(leg):
            x = leg[k]
            rows.append([x["variant"], x["R"], f"{x['n_params']:,}", ",".join(str(s) for s in x["seeds"]), x["n_seeds"], ms(x["speak"], 4), ms(x["think"], 4), ms(x["act"], 4), ms(x["macro"], 4)])
        L.append(table(["variant", "R", "params", "seeds", "n", "speak", "think", "act", "macro"], rows))
        L.append("")
    return "\n".join(L)


def f3_merged():
    """Merge runs from fork_more_f3*.json (main + parallel part files); rebuild aggregates."""
    runs = []
    for fn in sorted(HERE.glob("fork_more_f3*.json")):
        if fn.name in ("fork_more_f3_train.json",):
            continue
        d = load(fn.name)
        if not d or not isinstance(d.get("runs"), list):
            continue
        for r in d["runs"]:
            if not any(x.get("name") == r.get("name") and x["R"] == r["R"] and x["seed"] == r["seed"] for x in runs):
                runs.append(r)
    if not runs:
        return None
    out = {"runs": runs, "aggregate": {"new": {}, "anchors": {}, "legacy": {}}}
    for name in sorted({x["name"] for x in runs}):
        for R in sorted({x["R"] for x in runs if x["name"] == name}):
            rs = [x for x in runs if x["name"] == name and x["R"] == R]
            a = {}
            for k in ("speak", "think", "act", "macro"):
                vals = [r["test_acc"][k] for r in rs]
                a[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
            a.update({"name": name, "R": R, "n_seeds": len(rs), "n_params": rs[0]["n_params"], "lora_r": rs[0].get("lora_r"),
                      "train_seconds_mean": float(np.mean([x["train_seconds"] for x in rs]))})
            out["aggregate"]["new"][f"{name}_R{R}"] = a
    # anchors from #4d
    tr = load("fork_async_train.json")
    if tr:
        for variant in ("lora", "full"):
            for R in (6, 8):
                rs = [x for x in tr if x["variant"] == variant and x["R"] == R]
                if rs:
                    vals = [x["test_acc"]["macro"] for x in rs]
                    a = {"name": f"#4d_{variant}_r16", "R": R, "n_seeds": len(rs), "n_params": rs[0]["n_params"], "lora_r": 16 if variant == "lora" else None}
                    for k in ("speak", "think", "act", "macro"):
                        v = [x["test_acc"][k] for x in rs]
                        a[k] = {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}
                    out["aggregate"]["anchors"][f"#4d_{variant}_R{R}"] = a
    # legacy
    legruns = []
    for fn in ("fork_more_rank128_runs.json", "fork_rank128_runs.json", "fork_more_shared_runs.json", "fork_shared_runs.json"):
        d = load(fn)
        if isinstance(d, list):
            legruns.extend(d)
    groups = {}
    for r in legruns:
        groups.setdefault((r["variant"], r["R"]), []).append(r)
    for (variant, R), rs in sorted(groups.items()):
        rs_sorted = sorted(rs, key=lambda x: x["seed"])
        a = {"variant": variant, "R": R, "n_seeds": len(rs_sorted), "seeds": [x["seed"] for x in rs_sorted], "n_params": rs_sorted[0]["n_params"]}
        for k in ("speak", "think", "act", "macro"):
            vals = [x["test_acc"][k] for x in rs_sorted]
            a[k] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
        out["aggregate"]["legacy"][f"{variant}_R{R}"] = a
    return out


def f4_section(d):
    if not d or "aggregate" not in d or not d.get("aggregate"):
        return "## F4\n\n(no data yet)\n"
    agg = d["aggregate"]; tr = d.get("config") or {}
    L = ["## F4 异构深度 / 异步流（speak 2 / act 4 / think 8 + trunk 4；共享 branch 栈 R8 + 每分支 LoRA r16）", ""]
    L.append("### 质量（3k test，3 seeds 均值±sd）")
    L.append("")
    rows = []
    for mk in ("het", "lora_R6", "lora_R8"):
        if mk in agg["quality"]:
            q = agg["quality"][mk]
            rows.append([mk] + [ms(q[k], 4) for k in ("speak", "think", "act", "macro")])
    L.append(table(["模型", "speak", "think", "act", "macro"], rows))
    L.append("")
    v = agg["verdict"]
    qg = v["quality_gate"]
    L.append("质量门槛（speak≥.995, act≥.980, think≥.985, macro≥.990）：" + ("全部通过" if qg["all_pass"] else "未全部通过") + "；" + ", ".join(f"{k}={qg[k]['het']:.4f}({'过' if qg[k]['pass'] else '未过'})" for k in ("speak", "act", "think", "macro")))
    L.append("")
    L.append("### wall-clock（ms/seq，3 seeds 均值±sd）")
    L.append("")
    Bs = [k for k in agg["wall"]]
    order = ["het_serial", "het_stream", "het_batched", "lora_serial_R6", "lora_batched_R6", "lora_serial_R8", "lora_batched_R8"]
    for B in Bs:
        rows = [[m, ms(agg["wall"][B][m], 4)] for m in order if m in agg["wall"][B]]
        L.append(f"**{B}**")
        L.append("")
        L.append(table(["方法", "ms/seq"], rows))
        L.append("")
    L.append("### TTFB / TTA / TFO（CUDA event，ms；3 seeds 均值±sd；TTFB/TTA 从请求开始含 trunk；TFO 从 fork 点）")
    L.append("")
    for B in agg["event"]:
        rows = []
        for m in order:
            if m in agg["event"][B]:
                e = agg["event"][B][m]
                rows.append([m, ms(e["ttfb_ms"], 3), ms(e["tta_ms"], 3), ms(e["tfo_fork_ms"], 3) if "tfo_fork_ms" in e else "-"])
        L.append(f"**{B}**")
        L.append("")
        L.append(table(["方法", "TTFB", "TTA", "TFO(fork)"], rows))
        L.append("")
    L.append("### 预注册判读")
    L.append("")
    rows = []
    for B in [b for b in ("B1", "B32", "B128", "B512") if b in v["H4a_ttfb"]]:
        x = v["H4a_ttfb"][B]
        rows.append([B, x["best_het_ttfb_method"], f"{x['het_ttfb_ms']:.3f}", f"{x['lora_batched_R8_ttfb_ms']:.3f}", f"{x['lora_batched_R6_ttfb_ms']:.3f}", f"{x['ratio_vs_R8']:.3f}", f"{x['ratio_vs_R6']:.3f}"])
    L.append("**H4a TTFB**（判据：het 最优 TTFB ≤0.60×lora_batched R8 且 ≤0.70×lora_batched R6，B=1 与 B=128 均满足）")
    L.append("")
    L.append(table(["B", "het 最优方法", "het TTFB", "lora_batched R8", "lora_batched R6", "比 R8", "比 R6"], rows))
    L.append("")
    L.append(f"- H4a 通过: **{v['H4a_pass']}**")
    L.append("")
    rows = []
    for B in [b for b in ("B1", "B32", "B128", "B512") if b in v["H4b_total_wall"]]:
        x = v["H4b_total_wall"][B]
        rows.append([B, x["best_het_method"], f"{x['het_ms']:.4f}", f"{x['lora_batched_R8_ms']:.4f}", f"{x['lora_batched_R6_ms']:.4f}", f"{x['ratio_vs_R8']:.3f}", f"{x['ratio_vs_R6']:.3f}", "是" if x["pass_vs_R8_0.90"] else "否"])
    L.append("**H4b 总延迟**（判据：het 最优 wall ≤0.90×lora_batched R8，B=1/32/128 至少 2 个满足）")
    L.append("")
    L.append(table(["B", "het 最优方法", "het ms", "lora_batched R8", "lora_batched R6", "比 R8", "比 R6", "≤0.90×R8"], rows))
    L.append("")
    L.append(f"- H4b 通过: **{v['H4b_pass']}**")
    L.append("")
    rows = []
    for B in [b for b in ("B1", "B32", "B128", "B512") if b in v["H4c_stream_vs_serial"]]:
        x = v["H4c_stream_vs_serial"][B]
        rows.append([B, f"{x['stream_over_serial_wall']:.3f}", f"{x['stream_over_serial_ttfb']:.3f}", f"{x['stream_over_batched_ttfb']:.3f}", f"{x['stream_over_batched_wall']:.3f}", f"{x['batched_over_serial_wall']:.3f}"])
    L.append("**H4c 流并发本身**（het_stream vs het_serial / het_batched；≤0.90 才算流有增益）")
    L.append("")
    L.append(table(["B", "stream/serial wall", "stream/serial TTFB", "stream/batched TTFB", "stream/batched wall", "batched/serial wall"], rows))
    L.append("")
    L.append(f"- H4c 流并发有增益: **{v['H4c_stream_gain']}**（即非 ≤0.90 则无；收益归因于深度异构/分段）")
    L.append("")
    L.append("正确性 max abs logit diff：" + ", ".join(f"{k}={x:.2e}" for k, x in agg["correctness"].items()))
    L.append("")
    return "\n".join(L)


def main():
    parts = ["# fork_more 表格（自动生成，fork_more_report.py）", ""]
    f1 = load("fork_more_f1.json"); parts.append(f1_section(f1))
    parts.append(f1_recheck_section(f1, load("fork_more_f1_recheck.json")))
    f2 = load("fork_more_f2.json") or load("fork_more_f2_cpu.json"); parts.append(f2_section(f2, "F2 非对称 5 类 action loss（主：纯 expected-cost 训练）"))
    f2b = load("fork_more_f2_anchored.json") or load("fork_more_f2_anchored_cpu.json")
    if f2b:
        parts.append(f2_section(f2b, "F2b 消融修订：CE 锚定 + expected-cost（exploratory，见报告说明）"))
    parts.append(f3_section(f3_merged()))
    parts.append(f4_section(load("fork_more_f4.json")))
    txt = "\n".join(parts) + "\n"
    (HERE / "fork_more_tables.md").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
