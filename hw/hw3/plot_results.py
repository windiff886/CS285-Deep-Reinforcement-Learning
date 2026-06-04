import os
import glob
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


DATA_DIR = "data"
RESULTS_DIR = "results"


def plot_eval_return():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Each subfolder in data/ is one experiment run
    experiments = sorted(glob.glob(os.path.join(DATA_DIR, "hw3_*")))
    if not experiments:
        print(f"No experiment folders found in {DATA_DIR}/")
        return

    for exp_dir in experiments:
        event_files = glob.glob(os.path.join(exp_dir, "events.out.tfevents.*"))
        if not event_files:
            continue

        exp_name = os.path.basename(exp_dir)
        ea = EventAccumulator(event_files[0])
        ea.Reload()

        tags = ea.Tags().get("scalars", [])
        return_tags = [t for t in tags if "return" in t.lower()]
        if not return_tags:
            print(f"No return tags found in {exp_name}")
            continue

        plt.figure(figsize=(10, 6))
        for tag in return_tags:
            events = ea.Scalars(tag)
            steps = [e.step for e in events]
            values = [e.value for e in events]
            plt.plot(steps, values, label=tag)

        plt.xlabel("Environment Steps")
        plt.ylabel("Eval Return")
        plt.title(exp_name)
        plt.legend()
        plt.grid(True)

        save_path = os.path.join(RESULTS_DIR, f"{exp_name}.png")
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Saved: {save_path}")


if __name__ == "__main__":
    plot_eval_return()