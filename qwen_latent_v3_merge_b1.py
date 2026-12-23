"""Merge the B1 seeds-1,2 run (separate --out) into the main B1 JSON and recompute 3-seed agg.

Usage: python arch_test/qwen_latent_v3_merge_b1.py
Reads  qwen_latent_v3_fullbptt_lora_30.json        (seed 0 pilot)
       qwen_latent_v3_fullbptt_lora_s12_30.json    (seeds 1,2 run with --out)
Writes the merged main JSON and appends a note to the main log.  CPU only.
"""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from qwen_latent_v3_lib import save_json, classify_t30, REF  # noqa: E402

MAIN = HERE / "qwen_latent_v3_fullbptt_lora_30.json"
ADD = HERE / "qwen_latent_v3_fullbptt_lora_s12_30.json"
MAIN_LOG = HERE / "qwen_latent_v3_fullbptt_lora_30.log"


def main():
    main = json.load(open(MAIN, encoding="utf-8"))
    add = json.load(open(ADD, encoding="utf-8"))
    before = sorted(main["seeds"].keys())
    for s, rec in add["seeds"].items():
        main["seeds"][s] = rec
    main["seeds"] = {k: main["seeds"][k] for k in sorted(main["seeds"].keys(), key=int)}
    seeds = sorted(main["seeds"].keys(), key=int)
    final_list = [main["seeds"][s]["final"]["correct"] for s in seeds]
    best_list = [main["seeds"][s]["best_correct"] for s in seeds]
    mean_final = float(sum(final_list) / len(final_list))
    mean_best = float(sum(best_list) / len(best_list))
    main["agg"] = {"final_correct_list": final_list, "mean_final": mean_final,
                   "best_correct_list": best_list, "mean_best": mean_best,
                   "t30": classify_t30(mean_final), "mean_correct": mean_final,
                   "t120_gate": bool(mean_final > 17.0),
                   "best_mean_gate": bool(mean_best > 17.0),
                   "n_seeds": len(seeds)}
    main["config"]["seeds"] = [int(s) for s in seeds]
    main["merged_from"] = {"main": MAIN.name, "add": ADD.name, "merged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                           "note": "seeds 1,2 ran in a separate invocation (--out ..._s12_30.json) to avoid overwriting the seed-0 pilot; merged here."}
    main["total_seconds"] = float(main.get("total_seconds", 0.0)) + float(add.get("total_seconds", 0.0))
    main["finished_at"] = add.get("finished_at", main.get("finished_at"))
    save_json(main, MAIN)
    lines = ["", "[merge %s] merged seeds 1,2 from %s into main JSON (before: %s; now: %s)" %
             (time.strftime("%Y-%m-%d %H:%M:%S"), ADD.name, before, seeds)]
    for s in seeds:
        r = main["seeds"][s]
        lines.append("  seed %s: rounds=%s final=%d best=%d@step%d train_seconds=%.1f" %
                     (s, [(rd["step"], rd["eval"]["correct"]) for rd in r["rounds"]],
                      r["final"]["correct"], r["best_correct"], r["best_step"], r["train"]["elapsed_seconds"]))
    lines.append("  agg: final=%s mean=%.4f best=%s mean_best=%.4f t120_gate=%s" %
                 (final_list, mean_final, best_list, mean_best, main["agg"]["t120_gate"]))
    with open(MAIN_LOG, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("saved", MAIN)


if __name__ == "__main__":
    main()
