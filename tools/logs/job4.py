import subprocess, sys
for split, n in [("train",6500),("val",500),("test_id",500),("test_ood_objects",300),("test_ood_env",300),("test_ood_scenario",300),("test_ood_subtype",300)]:
    print("== split", split, flush=True)
    r = subprocess.call([sys.executable,"-u","-m","physgen","generate","--config","configs/full.yaml","--split",split,"--num-scenes",str(n),"--workers","6","--out","datasets/m2"])
    if r: sys.exit(r)
