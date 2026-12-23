"""CPU-only smoke for the Round-25 pure-latent follow-up scripts (B1-B5).

No CUDA kernels: Qwen+adapter loaded on CPU, a few rows only.  Checks:
  S1 real P checkpoints load / eval_on row0 matches saved GPU gen_ids (row0 is CPU/GPU-stable)
  S2 collect_ss(alpha=0) == teacher-forced extract_pairs (hidden alignment)
  S3 collect_ss(alpha=1) == collect_dagger on-policy pairs (pure P feedback)
  S4 collect_ss mixed alpha shapes/finiteness; alpha counts == sum(L_t-2)
  S5 train_mixed / train_scratch tiny CPU runs finite; train_scratch val stats present
  S6 cost loops: token/P_obs/P_nolm run; P_nolm hidden == P_obs hidden; P_obs row0 gen matches old
  S7 FlopCounterMode: P_obs decode FLOPs - P_nolm decode FLOPs ~= lm_head 2*896*151936
  S8 T30/T120 selection indices match saved JSONs (same as v2 smoke)
"""
import json
import os
import random
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import lm_qwen_loop as L
from qwen_latent_proj import Proj, build_train_rows, extract_pairs
from qwen_latent_v3_lib import (load_env, load_p, get_selected, eval_on, save_json, REF)
import qwen_latent_v3_ss as SS
import qwen_latent_v3_dagger as DG
import qwen_latent_v3_cost as COST


def main():
    out_path = HERE / "qwen_latent_v3_smoke_cpu.json"
    logf = open(str(out_path.with_suffix(".log")), "w", encoding="utf-8")
    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()
    checks = []
    def check(name, cond, detail=""):
        checks.append({"name": name, "ok": bool(cond), "detail": str(detail)})
        log("[smoke] %-56s %s  %s" % (name, "PASS" if cond else "FAIL", detail))
    t_start = time.time()
    args = types.SimpleNamespace(model_dir=str(ROOT / "models/Qwen2.5-0.5B-Instruct"),
                                 adapter_path=str(ROOT / "ckpt_QM8_MAWPS_full_s0/adapter.pt"),
                                 data=str(ROOT / "data/real/calc_mawps.json"),
                                 report=str(ROOT / "reports/QM8_MAWPS_full_s0.json"))
    from transformers import AutoTokenizer
    tok0 = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    sel30, meta30 = get_selected(tok0, args, 30, log)
    sel120, meta120 = get_selected(tok0, args, 120, log)
    for n_, sel_, ref in ((30, sel30, "qwen_latent_proj_seeds.json"), (120, sel120, "qwen_latent_proj_seeds_120.json")):
        old = json.load(open(str(HERE / ref), encoding="utf-8"))
        oi = [int(r["index"]) for r in old["seeds"]["0"]["per_row"]]
        ci = [int(r["index"]) for r in sel_]
        check("S8.selection_T%d_matches_saved" % n_, oi == ci, "n=%d" % len(ci))

    m, tok, W, Wf, runner = load_env(args, "cpu", log)
    P0 = load_p(0, "cpu")
    rows2 = sel30[:2]
    train_rows2 = build_train_rows(tok, args.data, max_len=64)
    # use the same two rows' train rows? train_rows are separate; use the first two train rows for collect tests
    trows = train_rows2[:2]
    ridx = [0, 1]

    # S1: eval_on row0 on CPU (row0 was CPU/GPU-stable in the v2 parity run)
    per, ev = eval_on(runner, P0, sel30[:1], 56)
    old0 = json.load(open(str(HERE / "qwen_latent_proj_seeds.json"), encoding="utf-8"))["seeds"]["0"]["per_row"][0]
    check("S1.eval_on_row0_cpu_matches_old", per[0]["gen_ids"] == old0["gen_ids"] and bool(per[0]["ok"]) == bool(old0["ok"]),
          "ok=%s old_ok=%s len=%d" % (per[0]["ok"], old0["ok"], len(per[0]["gen_ids"])))

    # S2/S3/S4: collect_ss alignment
    H_teach, T_teach, row_ids_t = extract_pairs(m, W, trows, "cpu")
    P0.eval()
    H_a0, T_a0, rid_a0, cnt_a0 = SS.collect_ss(m, W, P0, trows, [0.0], random.Random(0), ridx, "cpu", log_every=100, log=lambda *a: None)
    hd0 = float((H_a0 - H_teach).abs().max()) if H_a0.shape == H_teach.shape else float("nan")
    cos0 = torch.nn.functional.cosine_similarity(H_a0, H_teach, dim=-1) if H_a0.shape == H_teach.shape else None
    rel0 = float(((H_a0 - H_teach).norm(dim=-1) / H_teach.norm(dim=-1)).max()) if H_a0.shape == H_teach.shape else float("nan")
    # prefill (extract_pairs) vs incremental single-token forwards (collect_ss) differ only by bf16 rounding:
    # on CPU: cos min ~0.99982, mean abs diff ~0.078 on hidden norm ~226, T targets exact.
    check("S2.ss_alpha0_aligns_teacher_pairs", H_a0.shape == H_teach.shape and T_a0.shape == T_teach.shape
          and bool(torch.equal(T_a0, T_teach)) and float(cos0.min()) > 0.999 and rel0 < 0.05 and hd0 < 3.0,
          "H maxdiff=%g mean_abs=%.4f cos_min=%.5f rel_err_max=%.4f T_exact=%s pairs=%d (bf16 prefill-vs-incremental)" %
          (hd0, float((H_a0 - H_teach).abs().mean()), float(cos0.min()), rel0, bool(torch.equal(T_a0, T_teach)), H_a0.shape[0]))
    H_on, T_on = DG.collect_dagger(m, W, P0, trows, "cpu", log_every=100, log=lambda *a: None)
    H_a1, T_a1, rid_a1, cnt_a1 = SS.collect_ss(m, W, P0, trows, [1.0], random.Random(0), ridx, "cpu", log_every=100, log=lambda *a: None)
    check("S3.ss_alpha1_equals_dagger_onpolicy", H_a1.shape == H_on.shape and T_a1.shape == T_on.shape
          and bool(torch.equal(H_a1, H_on)) and bool(torch.equal(T_a1, T_on)),
          "H maxdiff=%g T maxdiff=%g pairs=%d" % (float((H_a1 - H_on).abs().max()), float((T_a1 - T_on).abs().max()), H_a1.shape[0]))
    H_mix, T_mix, rid_mix, cnt_mix = SS.collect_ss(m, W, P0, trows, [0.0, 0.25, 0.5, 0.75, 1.0], random.Random(7), ridx, "cpu", log_every=100, log=lambda *a: None)
    exp_pairs = int(sum(len(r["t_ids"]) - 1 for r in trows))
    exp_trans = int(sum(len(r["t_ids"]) - 2 for r in trows))
    check("S4.ss_mixed_shapes_finite_counts", H_mix.shape == (exp_pairs, 896) and bool(torch.isfinite(H_mix).all())
          and sum(cnt_mix.values()) == exp_trans and sorted(rid_mix.tolist()) == sorted([0] * (len(trows[0]["t_ids"]) - 1) + [1] * (len(trows[1]["t_ids"]) - 1)),
          "pairs=%d trans=%d counts=%s" % (exp_pairs, exp_trans, cnt_mix))

    # S5: tiny training helpers
    Psmall = Proj(896, 32)
    DG.train_mixed(Psmall, H_teach[:16], T_teach[:16], H_on[:16], T_on[:16], steps=5, bs=8, lr=5e-4, seed=0, device="cpu", log=lambda *a: None)
    with torch.no_grad():
        y = Psmall(H_teach[:4])
    check("S5.train_mixed_tiny_finite", bool(torch.isfinite(y).all()) and tuple(y.shape) == (4, 896), "shape=%s" % (tuple(y.shape),))
    row_ids_all = torch.cat([row_ids_t, rid_mix], 0)
    H_all = torch.cat([H_teach, H_mix], 0); T_all = torch.cat([T_teach, T_mix], 0)
    Pscr, st = SS.train_scratch(H_all, T_all, row_ids_all, 2, 896, 32, 5, 8, 1e-3, 0, "cpu", log=lambda *a: None)
    check("S5.train_scratch_tiny_finite", bool(np.isfinite(st["val"]["mse"])) and "cos" in st["val"] and st["val"]["n_pairs"] > 0,
          "val_mse=%.4f val_cos=%.4f n_val=%d" % (st["val"]["mse"], st["val"]["cos"], st["val"]["n_pairs"]))

    # S6: cost loops on row0 (CPU)
    row0 = sel30[0]
    gen_tok = COST.loop_token(m, P0, row0, Wf, 56, "cpu")
    gen_obs, hs_obs = COST.loop_proj_obs(m, P0, row0, Wf, 56, "cpu", record_hidden=True)
    gen_nolm, hs_nolm = COST.loop_proj_nolm(m, P0, row0, Wf, 56, "cpu", len(gen_obs), record_hidden=True)
    hd = max(float((a - b).abs().max()) for a, b in zip(hs_obs, hs_nolm))
    check("S6.cost_P_nolm_hidden_equals_P_obs", len(hs_obs) == len(hs_nolm) == len(gen_obs) and hd == 0.0,
          "steps=%d hidden_maxdiff=%g" % (len(gen_obs), hd))
    check("S6.cost_P_obs_row0_matches_old", COST.decode_content(gen_obs) == old0["gen_ids"] and len(gen_obs) == len(old0["gen_ids"]) + 1,
          "P_obs gen len=%d old content len=%d" % (len(gen_obs), len(old0["gen_ids"])))
    old_tok = json.load(open(str(HERE / "latent_feedback.json"), encoding="utf-8"))["conditions"]["token_feedback"]["per_row"][0]
    check("S6.cost_token_row0_cpu_matches_old(optional)", COST.decode_content(gen_tok) == [int(x) for x in old_tok["gen_ids"]],
          "token content len=%d old=%d (CPU bf16 may differ; info only)" % (len(COST.decode_content(gen_tok)), len(old_tok["gen_ids"])))

    # S7: FlopCounterMode on CPU row0 (P_obs vs P_nolm); decode diff should be lm_head = 2*896*151936
    try:
        f_obs, n_obs = COST.loop_flops(m, P0, row0, Wf, "P_obs", "cpu", 56)
        pf_obs = COST.prefill_flops(m, P0, row0, Wf, "P_obs", "cpu")
        f_nolm, n_nolm = COST.loop_flops(m, P0, row0, Wf, "P_nolm", "cpu", 56, n_steps=len(gen_obs))
        pf_nolm = COST.prefill_flops(m, P0, row0, Wf, "P_nolm", "cpu")
        dec_obs = f_obs - pf_obs; dec_nolm = f_nolm - pf_nolm
        lm = 2 * 896 * 151936
        diff = dec_obs - dec_nolm
        per_step_diff = diff / max(1, n_obs - 1)
        check("S7.flops_P_obs_minus_P_nolm_decode_equals_lm_head", abs(per_step_diff - lm) <= 0.02 * lm,
              "decode_obs=%.3fM decode_nolm=%.3fM per_decode_step_diff=%.3fM lm_head=%.3fM (steps %d/%d; diff/steps=%.2fM)" %
              (dec_obs / 1e6, dec_nolm / 1e6, per_step_diff / 1e6, lm / 1e6, n_obs, n_nolm, diff / 1e6))
    except Exception as e:  # noqa: BLE001
        check("S7.flops_P_obs_minus_P_nolm_decode_equals_lm_head", False, "FlopCounterMode failed: %r" % (e,))

    out = {"smoke_device": "cpu", "note": "CPU-only; Qwen+adapter loaded on CPU; no CUDA kernels",
           "checks": checks, "all_passed": bool(all(c["ok"] for c in checks)),
           "n_checks": len(checks), "elapsed_seconds": time.time() - t_start,
           "ref": REF}
    save_json(out, out_path)
    log("[smoke] all_passed=%s checks=%d failed=%s -> %s" % (out["all_passed"], len(checks), [c["name"] for c in checks if not c["ok"]], out_path))
    logf.close()
    raise SystemExit(0 if out["all_passed"] else 2)


if __name__ == "__main__":
    main()
