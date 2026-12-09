"""Plot train/val loss for one or more runs.   python phaseA_scratch/plot_loss.py runs/tiny14m runs/gpt46m"""
import csv, sys
import matplotlib.pyplot as plt

for run in sys.argv[1:]:
    rows = [list(map(float, r)) for r in csv.reader(open(f"{run}/log.csv"))]
    steps, train, val = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
    name = run.rstrip("/").split("/")[-1]
    line, = plt.plot(steps, val, label=f"{name} val")
    plt.plot(steps, train, "--", color=line.get_color(), alpha=0.6, label=f"{name} train")
plt.xlabel("step"); plt.ylabel("loss (nats/token)"); plt.legend(); plt.grid(alpha=0.3)
plt.title("From-scratch GPT on Python code")
plt.savefig("loss_curves.png", dpi=150, bbox_inches="tight"); print("saved loss_curves.png")
