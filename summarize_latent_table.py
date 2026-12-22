import json
d = json.load(open("arch_test/latent_feedback.json", encoding="utf-8"))
cs = d["conditions"]
hdr = ("cond", "acc", "top1", "H", "rep", "runmax", "dist", "top_tok", "nonascii", "eqrows", "parse", "schar", "tailTop10", "tailDist")
print(" | ".join(hdr))
for n, c in cs.items():
    a = c["aggregate"]
    t = a["top_token"]
    nonascii = a["token_categories"]["non_ascii_frac"]
    eq = a["equals_hash_arith"]
    print(" | ".join(map(str, [
        n, f"{a['correct']}/{a['n_rows']}", f"{a['mean_top1_prob']:.3f}", f"{a['mean_entropy_nats']:.3f}",
        f"{a['immediate_repeat_fraction']:.3f}", a["longest_identical_token_run"], f"{a['distinct_token_ratio']:.4f}",
        f"{t['decoded']!r} {t['frac']:.3f}", f"{nonascii:.3f}", eq["rows_with_equals"],
        eq["total_parseable_arith_lines"], a["rows_single_unique_char_text"], f"{a['mean_top_token_frac_last10']:.3f}",
        f"{a['mean_distinct_tokens_last10']:.2f}",
    ])))
print("\nnorms / ratios for selected conditions:")
for n in ("token_feedback", "raw_postnorm_h", "raw_prenorm_h", "normmatched_h_x0.25", "normmatched_h_x0.5", "normmatched_h_x1.0",
          "normmatched_h_x2.0", "prenorm_matched_h_x1.0", "vocabmean_matched_h_x1.0", "soft_embed_full", "soft_embed_topk64"):
    a = cs[n]["aggregate"]
    fin = a["feedback_input_norm"]["feedback_steps"] if "feedback_steps" in a["feedback_input_norm"] else a["feedback_input_norm"]
    pn = a["postnorm_h_norm"]["feedback_steps"]
    print(n, "inputL2", round(fin["mean"], 4), "ratio_target", round(fin["ratio_mean_to_target_l2"], 2),
          "frac_out", round(fin["frac_outside_baseline_token_minmax"], 3),
          "postH", round(pn["mean"], 2), "ratio", round(pn["ratio_mean_to_target_l2"], 1),
          "cos", round(a["cos_postnorm_h_vs_argmax_embed"]["feedback_steps"]["mean"], 3))
print("\nexamples:")
for n in ("raw_postnorm_h", "normmatched_h_x1.0", "token_feedback"):
    print("\n==", n)
    for s in cs[n]["examples"]["full_outputs"][:4]:
        print(" idx", s.get("index"), "ok", s.get("ok"), "top", s.get("top_token"), "text", repr(s.get("text", "")[:240]))
print("\nmeta", d.get("meta"))
