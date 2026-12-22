"""Aggregate seeds of latent_vs_cot_mul.py (3-digit x 1-digit long multiplication)."""
import glob, json, sys
import numpy as np

paths = sys.argv[1:] or sorted(glob.glob("arch_test/mul3x1_seed*.json"))
runs = [json.load(open(p, encoding="utf-8")) for p in paths]
print("files:", paths)
out = {"n_seeds": len(runs), "files": paths, "seeds": [r["config"]["seed"] for r in runs]}


def ms(vals):
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "per_seed": [float(v) for v in a]}


out["token"] = {
    "params": runs[0]["token_params"],
    "answer_exact_acc": ms([r["token"]["answer_exact_acc"] for r in runs]),
    "answer_digit_acc": ms([r["token"]["answer_digit_acc"] for r in runs]),
    "intermediate_token_acc": ms([r["token"]["intermediate_token_acc"] for r in runs]),
    "full_chain_exact_acc": ms([r["token"]["full_chain_exact_acc"] for r in runs]),
    "train_seconds": ms([r["token"]["train_seconds"] for r in runs]),
}
out["latent_final"] = {
    "params": runs[0]["latent_params"],
    "answer_exact_acc": ms([r["latent_final"]["answer_exact_acc"] for r in runs]),
    "answer_digit_acc": ms([r["latent_final"]["answer_digit_acc"] for r in runs]),
    "intermediate_token_acc": ms([r["latent_final"]["intermediate_token_acc"] for r in runs]),
    "answer_nll": ms([r["latent_final"]["answer_nll"] for r in runs]),
    "train_seconds": ms([r["latent_final"]["train_seconds"] for r in runs]),
}
out["latent_distill"] = {
    "params": runs[0]["latent_params"],
    "answer_exact_acc": ms([r["latent_distill"]["answer_exact_acc"] for r in runs]),
    "answer_digit_acc": ms([r["latent_distill"]["answer_digit_acc"] for r in runs]),
    "intermediate_token_acc": ms([r["latent_distill"]["intermediate_token_acc"] for r in runs]),
    "answer_nll": ms([r["latent_distill"]["answer_nll"] for r in runs]),
    "train_seconds": ms([r["latent_distill"]["train_seconds"] for r in runs]),
    "per_step_acc": [r["latent_distill"]["per_step_acc"] for r in runs],
}
out["params_match_all"] = all(r["params_match"] for r in runs)
out["config"] = runs[0]["config"]
out["flops"] = runs[0]["flops"]
json.dump(out, open("arch_test/latent_vs_cot_mul_summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("wrote arch_test/latent_vs_cot_mul_summary.json")
for tag in ("token", "latent_final", "latent_distill"):
    o = out[tag]
    print(f"\n{tag}: params={o['params']}")
    for k in ("answer_exact_acc", "answer_digit_acc", "intermediate_token_acc", "full_chain_exact_acc", "answer_nll"):
        if k in o:
            print(f"  {k}: {o[k]['mean']:.4f} ± {o[k]['sd']:.4f}  {o[k]['per_seed']}")
print("\nFLOPs:", json.dumps(out["flops"], indent=1))
