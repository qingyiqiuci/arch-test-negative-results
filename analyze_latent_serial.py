"""Aggregate seeds of latent_vs_cot.py (tracking task)."""
import glob, json, sys
import numpy as np

paths = sys.argv[1:] or sorted(glob.glob("arch_test/tracking_seed*.json"))
runs = [json.load(open(p, encoding="utf-8")) for p in paths]
print("files:", paths)
out = {"n_seeds": len(runs), "files": paths, "seeds": [r["config"]["seed"] for r in runs]}


def ms(key, vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "per_seed": [float(v) for v in a]}


out["token"] = {
    "params": runs[0]["token_params"],
    "answer_acc": ms("a", [r["token"]["answer_acc"] for r in runs]),
    "chain_step_acc": ms("a", [r["token"]["chain_step_acc"] for r in runs]),
    "exact_chain_acc": ms("a", [r["token"]["exact_chain_acc"] for r in runs]),
    "teacher_forced_token_acc": ms("a", [r["token"]["teacher_forced_token_acc"] for r in runs]),
    "train_seconds": ms("a", [r["token"]["train_seconds"] for r in runs]),
}
out["latent_final"] = {
    "params": runs[0]["latent_params"],
    "answer_acc": ms("a", [r["latent_final"]["answer_acc"] for r in runs]),
    "state_step_acc_mean": ms("a", [r["latent_final"]["state_step_acc_mean"] for r in runs]),
    "answer_nll": ms("a", [r["latent_final"]["answer_nll"] for r in runs]),
    "train_seconds": ms("a", [r["latent_final"]["train_seconds"] for r in runs]),
}
out["latent_distill"] = {
    "params": runs[0]["latent_params"],
    "answer_acc": ms("a", [r["latent_distill"]["answer_acc"] for r in runs]),
    "state_step_acc_mean": ms("a", [r["latent_distill"]["state_step_acc_mean"] for r in runs]),
    "answer_nll": ms("a", [r["latent_distill"]["answer_nll"] for r in runs]),
    "train_seconds": ms("a", [r["latent_distill"]["train_seconds"] for r in runs]),
    "per_t": [r["latent_distill"]["state_step_acc_per_t"] for r in runs],
}
out["params_match_all"] = all(r["params_match"] for r in runs)
out["config"] = runs[0]["config"]
out["flops"] = runs[0]["flops"]
json.dump(out, open("arch_test/latent_vs_cot_tracking_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote arch_test/latent_vs_cot_tracking_summary.json")
for tag in ("token", "latent_final", "latent_distill"):
    o = out[tag]
    print(f"\n{tag}: params={o['params']}")
    for k in ("answer_acc", "chain_step_acc", "exact_chain_acc", "state_step_acc_mean", "answer_nll"):
        if k in o:
            print(f"  {k}: {o[k]['mean']:.4f} ± {o[k]['sd']:.4f}  {o[k]['per_seed']}")
print("\nFLOPs:", json.dumps(out["flops"], indent=1))
