import json
c = json.load(open('skill_kv_distill_config.json', encoding='utf-8'))
c['steps'] = 240
c['bs'] = 8
c['pilot_steps'] = 240
c['warmup_steps'] = 20
json.dump(c, open('skill_kv_distill_config.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)

p = json.load(open('skill_kv_distill_probe.json', encoding='utf-8'))
p['meta']['sha_fix_note'] = ('Attempts 4-6 use identical prompts (SYS + train[:29] multi-turn, assistant content "Answer: <target>", '
                             '638 skill tokens, Base 53/100, Teacher 69/100). skill_kv_distill_skill.txt is the human-readable canonical render; '
                             'its rendering had doubled "Answer: Answer:" in attempt 4 (sha 2e6465d2) and was corrected for attempt 5-6 '
                             '(sha d34795f0). Prompts/messages/numeric results unchanged. selected = attempt 6 (same sha as attempt 5). '
                             'No test/hyperparameter changes.')
p['meta']['external_probes'] = {
    'SVAMP_v1_system_text_k12_runner': {'base': 170, 'teacher': 170, 'n': 300, 'delta_pp': 0.0, 'attempt': 1},
    'SVAMP_v2_multi_turn_k12_runner': {'base': 170, 'teacher': 140, 'n': 300, 'delta_pp': -10.0, 'attempt': 2},
    'SVAMP_lead': {'system_text_delta_pp': 3.0, 'multi_turn_delta_pp': -11.0, 'plain_delta_pp': -17.0,
                   'source': '_lead_probe*.json'},
    'GSM8K300_lead': {'base': 23, 'teacher': 23, 'n': 80, 'delta_pp': 0.0,
                      'source': '_lead_probe2_gsm8k_plain_k5.json (dev 80, plain k5)'},
    'BBH_screen_lead_dev60': {
        'boolean_expressions': {'k': 29, 'base': 0.417, 'teacher': 0.750, 'delta_pp': 33.3, 'skill_tokens': 638},
        'logical_deduction_three_objects': {'k': 12, 'base': 0.300, 'teacher': 0.325, 'delta_pp': 2.5, 'skill_tokens': 1339},
        'tracking_shuffled_objects_three_objects': {'k': 11, 'base': 0.350, 'teacher': 0.275, 'delta_pp': -7.5, 'skill_tokens': 1395},
        'web_of_lies': {'k': 24, 'base': 0.525, 'teacher': 0.525, 'delta_pp': 0.0, 'skill_tokens': 1402},
        'source': '_lead_bbh_screen.json'},
    'BBH_boolean_lead_test100_k29': {'base': 53, 'teacher': 69, 'n': 100, 'delta_pp': 16.0, 'skill_tokens': 638,
                                     'source': '_lead_bbh_test.json'},
    'BBH_boolean_runner_failed_auto_k39': {'base': 51, 'teacher': 64, 'n': 100, 'delta_pp': 13.0, 'skill_tokens': 858,
                                           'attempt': 3, 'why_failed': 'auto k=39 (target 850) instead of lead k=29; fixed in later attempts'},
    'BBH_other_tasks_runner_dev_note': 'runner tested multistep_arithmetic_two on dev train[60:100] with lead/steps styles: Base 1/40=0.025 (below 20% gate; teacher 0-1/40) -> not viable; not run on test.',
}
p['meta']['dev_scans'] = {
    'BBH:boolean_expressions': {
        'split': 'train[60:120] (60 examples, from train split; NEVER test)',
        'base_acc_with_fmt_system': 0.4333,
        'runner_partial_scan': [{'k': 4, 'skill_tokens': 88, 'teacher_acc': 0.70}, {'k': 8, 'skill_tokens': 176, 'teacher_acc': 0.6667},
                                {'k': 12, 'skill_tokens': 264, 'teacher_acc': 0.70}, {'k': 16, 'skill_tokens': 352, 'teacher_acc': 0.75},
                                {'k': 20, 'skill_tokens': 440, 'teacher_acc': 0.7167}, {'k': 24, 'skill_tokens': 528, 'teacher_acc': 0.7833},
                                {'k': 28, 'skill_tokens': 616, 'teacher_acc': 0.7833}, {'k': 32, 'skill_tokens': 704, 'teacher_acc': 0.80},
                                {'k': 36, 'skill_tokens': 792, 'teacher_acc': 0.7167}, {'k': 40, 'skill_tokens': 880, 'teacher_acc': 0.7667},
                                {'k': 44, 'skill_tokens': 968, 'teacher_acc': 0.75}],
        'scan_note': 'partial scan only (k=4..44); process was terminated by lead at k=44 due to GPU memory; full scan file was not written. Values transcribed from console output. k=29 chosen by lead dev tests: Base .417 / Teacher .750 (dev 60); k=59 (1298 tok) Teacher .650.',
        'lead_k29': {'base': 0.417, 'teacher': 0.750, 'dev_n': 60, 'skill_tokens': 638},
        'lead_k59': {'teacher': 0.650, 'skill_tokens': 1298},
        'note': 'k was selected on dev (train[60:120]) only; test[150:250] used only for the Phase-0 gate after freezing k=29.'
    }
}
json.dump(p, open('skill_kv_distill_probe.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('config steps/bs/pilot/warmup:', c['steps'], c['bs'], c['pilot_steps'], c['warmup_steps'])
print('probe attempts:', len(p['attempts']), 'selected:', p['selected']['attempt_no'], p['selected']['skill_sha256'][:8], p['selected']['skill_tokens']['skill_tokens_mean'])
