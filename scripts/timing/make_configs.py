"""Generate timing configs: <dataset> x {hstu,hstu-large} x {einsum,triton}."""
import glob, os, sys

OUT = "configs/timing"
EPOCH_OVERRIDE = {}  # e.g. {"ml-3b": 3}; filled from argv "ds=N"
for a in sys.argv[1:]:
    k, v = a.split("=")
    EPOCH_OVERRIDE[k] = int(v)

SRC = {
    "ml-1m": "configs/ml-1m/hstu-sampled-softmax-n128{}-final.gin",
    "ml-20m": "configs/ml-20m/hstu-sampled-softmax-n128{}-final.gin",
    "amzn-books": "configs/amzn-books/hstu-sampled-softmax-n512{}-final.gin",
    "ml-3b": "configs/ml-3b/hstu-sampled-softmax-n96-seqlen500{}-final.gin",
}
os.makedirs(OUT, exist_ok=True)
os.makedirs("logs/timing", exist_ok=True)
for ds, tmpl in SRC.items():
    for model, suffix in (("hstu", ""), ("hstu-large", "-large")):
        base = open(tmpl.format(suffix)).read()
        for kern in ("einsum", "triton"):
            name = f"{ds}_{model}_{kern}"
            extra = [
                "",
                "# --- timing overrides ---",
                "train_fn.detect_anomaly = False",
                "train_fn.profile_timing = True",
                f'train_fn.timing_output = "logs/timing/{name}.jsonl"',
            ]
            if ds in EPOCH_OVERRIDE:
                extra.append(f"train_fn.num_epochs = {EPOCH_OVERRIDE[ds]}")
            if kern == "triton":
                extra += [
                    'hstu_encoder.attention_kernel = "triton"',
                    "hstu_encoder.enable_relative_attention_bias = False",
                ]
            open(f"{OUT}/{name}.gin", "w").write(base + "\n".join(extra) + "\n")
print(sorted(os.listdir(OUT)))
