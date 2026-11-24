"""Run timing jobs, one exclusive GPU per job, longest datasets first."""
import os, subprocess, sys, time, queue, threading

DATASETS = ["amzn-books", "ml-20m", "ml-1m", "ml-3b"]
JOBS = [f"{ds}_{m}_{k}" for ds in DATASETS for m in ("hstu-large", "hstu") for k in ("einsum", "triton")]
GPUS = list(range(8))
free = queue.Queue()
for g in GPUS:
    free.put(g)

def run(i, name):
    if name.startswith("ml-3b"):
        while not os.path.exists("tmp/ml-3b/16x32_15.csv") and not os.path.exists("logs/ml-3b-prep/ready"):
            time.sleep(60)
    g = free.get()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
    with open(f"logs/timing/{name}.log", "w") as f:
        p = subprocess.Popen([sys.executable, "main.py", f"--gin_config_file=configs/timing/{name}.gin",
                              f"--master_port={12500 + i}"], stdout=f, stderr=subprocess.STDOUT, env=env)
        print(f"start {name} gpu{g}", flush=True)
        p.wait()
    print(f"done {name} rc={p.returncode}", flush=True)
    free.put(g)

threads = []
for i, name in enumerate(JOBS):
    # start in order: wait for a free GPU before launching the next job
    g = free.get(); free.put(g)
    t = threading.Thread(target=run, args=(i, name)); t.start(); threads.append(t)
    time.sleep(2)
for t in threads:
    t.join()
