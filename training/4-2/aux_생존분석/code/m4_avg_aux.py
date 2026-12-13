import sys, os, numpy as np
out, ins = sys.argv[1], sys.argv[2:]
os.makedirs(out, exist_ok=True)
for s in ("dev", "valid"):
    D = [np.load(p.replace("@", s)) for p in ins]
    for d in D[1:]:
        assert list(d["label_files"]) == list(D[0]["label_files"]) and np.array_equal(d["n_utt"], D[0]["n_utt"])
    np.savez_compressed(f"{out}/aux_{s}.npz", aux=np.mean([d["aux"].astype(np.float64) for d in D], 0), label_files=D[0]["label_files"], n_utt=D[0]["n_utt"])
print("avg ok", out)
