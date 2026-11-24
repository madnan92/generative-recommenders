import glob, json, statistics as st
print("job | ep | e2e_h | train/ep | fwd | bwd | opt | data | eval/ep | (steady state: epochs>=1, seconds)")
for f in sorted(glob.glob("logs/timing/*.jsonl")):
    r = [json.loads(l) for l in open(f)]
    ss = r[1:] or r
    m = lambda k: st.mean(x[k] for x in ss)
    try: e2e = json.load(open(f + ".summary.json"))["end_to_end_s"] / 3600
    except Exception: e2e = float("nan")
    print(f"{f.split('/')[-1][:-6]} | {len(r)} | {e2e:.2f} | {m('train_s'):.0f} | {m('forward_s'):.0f} | {m('backward_s'):.0f} | {m('optimizer_s'):.1f} | {m('data_s'):.0f} | {m('eval_s'):.0f}")
