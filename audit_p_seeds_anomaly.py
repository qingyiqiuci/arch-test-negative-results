"""Audit the 67/67/67 P-seed total on the 120-row test subset.

Checks: checkpoint SHA256 + weight differences; per-question predictions and
correctness patterns across seeds (30 test and 120 test); cross-check seed0 120
against the earlier qwen_latent_hybrid_120 proj run. Writes ANOMALY_67_AUDIT.json.
"""
import hashlib, json, os
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "arch_test")


def h(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    out = {"p_checkpoints": {}, "weight_diffs": {}}
    sds = {}
    for s in (0, 1, 2):
        p = os.path.join(A, f"qwen_latent_proj_s{s}.pt")
        sds[s] = torch.load(p, map_location="cpu", weights_only=True)
        out["p_checkpoints"][str(s)] = {"path": f"arch_test/qwen_latent_proj_s{s}.pt",
                                        "bytes": os.path.getsize(p), "sha256": h(p)}
    for a, b in ((0, 1), (0, 2), (1, 2)):
        diffs = {k: float((sds[a][k] - sds[b][k]).abs().max().item()) for k in sds[a]}
        out["weight_diffs"][f"{a}_vs_{b}"] = {"max_abs_diff": max(diffs.values()),
                                               "per_key_max_abs_diff": diffs,
                                               "keys_differing": sum(v > 0 for v in diffs.values()),
                                               "n_keys": len(diffs)}
    for fn, label in (("qwen_latent_proj_seeds.json", "30_test"), ("qwen_latent_proj_seeds_120.json", "120_test")):
        d = json.load(open(os.path.join(A, fn), encoding="utf-8"))
        ps = {s: d["seeds"][s]["per_row"] for s in ("0", "1", "2")}
        n = len(ps["0"])
        oks = {s: [bool(r["ok"]) for r in ps[s]] for s in ("0", "1", "2")}
        gens = {s: [tuple(r.get("gen_ids", [])) for r in ps[s]] for s in ("0", "1", "2")}
        ans = {s: [r.get("answer") for r in ps[s]] for s in ("0", "1", "2")}
        info = {"n": n, "ids_same_order": all(ps["0"][i]["id"] == ps[s][i]["id"] for s in ("1", "2") for i in range(n)),
                "correct": {s: int(sum(oks[s])) for s in ("0", "1", "2")},
                "identical_gen_across_3": int(sum(len({gens[s][i] for s in ("0", "1", "2")}) == 1 for i in range(n))),
                "pairs": {}}
        for a, b in (("0", "1"), ("0", "2"), ("1", "2")):
            discord = [{"id": ps[a][i]["id"], "ok_a": oks[a][i], "ok_b": oks[b][i]} for i in range(n) if oks[a][i] != oks[b][i]]
            info["pairs"][f"{a}_vs_{b}"] = {
                "ok_pattern_diff": len(discord), "gen_ids_diff": sum(gens[a][i] != gens[b][i] for i in range(n)),
                "answer_diff": sum(ans[a][i] != ans[b][i] for i in range(n)),
                "discordant": discord}
        info["correct_id_sets"] = {s: sorted(ps[s][i]["id"] for i in range(n) if oks[s][i]) for s in ("0", "1", "2")}
        info["sets_equal"] = {f"{a}_vs_{b}": set(info["correct_id_sets"][a]) == set(info["correct_id_sets"][b])
                              for a, b in (("0", "1"), ("0", "2"), ("1", "2"))}
        info["examples_diff_rows"] = []
        diff_rows = [k for k in range(n) if len({gens[s][k] for s in ("0", "1", "2")}) > 1][:3]
        for i in diff_rows:
            info["examples_diff_rows"].append({"id": ps["0"][i]["id"], "question": ps["0"][i]["question"][:70],
                                               "gold": ps["0"][i]["gold"],
                                               "answers": {s: ans[s][i] for s in ("0", "1", "2")},
                                               "ok": {s: oks[s][i] for s in ("0", "1", "2")}})
        out[label] = info
    # cross-check seed0 120 vs earlier hybrid_120 proj variant
    try:
        a = json.load(open(os.path.join(A, "qwen_latent_proj_seeds_120.json"), encoding="utf-8"))["seeds"]["0"]["per_row"]
        b = json.load(open(os.path.join(A, "qwen_latent_hybrid_120.json"), encoding="utf-8"))["variants"]["proj_0.0"]["per_row"]
        out["crosscheck_seed0_vs_hybrid120_proj"] = {
            "n": len(a), "ids_same_order": [r["id"] for r in a] == [r["id"] for r in b],
            "ok_match": sum(r["ok"] == q["ok"] for r, q in zip(a, b)),
            "text_match": sum(r["text"] == q["text"] for r, q in zip(a, b))}
    except Exception as e:
        out["crosscheck_error"] = repr(e)
    json.dump(out, open(os.path.join(A, "ANOMALY_67_AUDIT.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("hashes:")
    for s, v in out["p_checkpoints"].items():
        print(" ", s, v["bytes"], v["sha256"][:16])
    print("weight diffs:", {k: (round(v["max_abs_diff"], 4), v["keys_differing"]) for k, v in out["weight_diffs"].items()})
    for label in ("30_test", "120_test"):
        I = out[label]
        print(label, "correct", I["correct"], "identical_gen", I["identical_gen_across_3"], "/", I["n"])
        for p, v in I["pairs"].items():
            print("  ", p, "ok_diff", v["ok_pattern_diff"], "gen_diff", v["gen_ids_diff"], "answer_diff", v["answer_diff"])
        print("   sets_equal", I["sets_equal"])
    print("crosscheck", out.get("crosscheck_seed0_vs_hybrid120_proj"))


if __name__ == "__main__":
    main()
