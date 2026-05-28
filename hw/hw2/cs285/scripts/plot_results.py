import os
import numpy as np
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


DATA_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "../../data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "../../results")


def read_scalar(data_dir, tag):
    ea = EventAccumulator(data_dir)
    ea.Reload()
    events = ea.Scalars(tag)
    steps = [e.step for e in events]
    values = [e.value for e in events]
    return np.array(steps), np.array(values)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for name in sorted(os.listdir(DATA_DIR)):
        full = os.path.join(DATA_DIR, name)
        if not os.path.isdir(full):
            continue

        try:
            envsteps, _ = read_scalar(full, "Train_EnvstepsSoFar")
            _, values = read_scalar(full, "Eval_AverageReturn")
        except Exception:
            print(f"Skipping {name}: no scalar data")
            continue

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(envsteps, values)
        ax.set_xlabel("Environment Steps")
        ax.set_ylabel("Eval Average Return")
        ax.set_title(name)
        ax.grid(True, alpha=0.3)

        path = os.path.join(RESULTS_DIR, f"{name}.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {path}")

    print("Done.")


if __name__ == "__main__":
    main()