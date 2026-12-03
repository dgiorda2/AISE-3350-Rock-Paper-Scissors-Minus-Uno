#simulates 300 rounds (where both players follow the computer recommendation)

import csv
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from rps1_strategy import SHAPES, rps_payoff, recommend, stage1_game, solve_zero_sum

LOG_PATH = "rounds.csv"
FIELDS = ["round", "my_hands", "their_hands", "my_kept", "their_kept", "score", "expected"]


#log one finished round: score is +1 win, 0 tie, -1 loss
def log_round(my_hands, their_hands, my_kept, their_kept, expected, path=LOG_PATH):
    rounds = load_rounds(path)
    new_file = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({
            "round": len(rounds) + 1,
            "my_hands": "".join(my_hands),
            "their_hands": "".join(their_hands),
            "my_kept": my_kept,
            "their_kept": their_kept,
            "score": rps_payoff(my_kept, their_kept),
            "expected": round(float(expected), 4) + 0.0,
        })


def load_rounds(path=LOG_PATH):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


#running stats after each round
def running_stats(rounds):
    scores = np.array([int(r["score"]) for r in rounds])
    expected = np.array([float(r["expected"]) for r in rounds])
    n = np.arange(1, len(scores) + 1)
    return {
        "n": n,
        "win_rate": np.cumsum(scores == 1) / n * 100,
        "tie_rate": np.cumsum(scores == 0) / n * 100,
        "loss_rate": np.cumsum(scores == -1) / n * 100,
        "avg_score": np.cumsum(scores) / n,
        "avg_expected": np.cumsum(expected) / n,
    }


#draw both panels; pass fig/axes back in to redraw the same window live
#theory = (win, tie, loss) odds from theory.py; if given, draw them as dashed targets
def plot_success(rounds, fig=None, axes=None, save_path=None, theory=None):
    if fig is None:
        fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    top, bottom = axes
    top.clear()
    bottom.clear()

    if not rounds:
        top.set_title("No rounds logged yet")
        return fig, axes

    s = running_stats(rounds)

    #top: win / tie / loss rate
    top.plot(s["n"], s["win_rate"], color="#2a9d8f", lw=2.2, label="Win")
    top.plot(s["n"], s["tie_rate"], color="#adb5bd", lw=1.5, label="Tie")
    top.plot(s["n"], s["loss_rate"], color="#e76f51", lw=1.5, label="Loss")
    if theory is not None:
        for odds, color in zip(theory, ["#2a9d8f", "#adb5bd", "#e76f51"]):
            top.axhline(odds * 100, color=color, lw=1.2, ls="--")
    top.set_ylim(0, 100)
    top.set_ylabel("% of rounds so far")
    title = "Simulated" if theory is not None else "RPS-1"
    top.set_title(f"{title} outcomes over {len(rounds)} rounds "
                  f"(dashed = theoretical odds)" if theory is not None else
                  f"RPS-1 success rate — {len(rounds)} rounds, win rate {s['win_rate'][-1]:.1f}%",
                  loc="left")
    top.legend(loc="upper right", frameon=False, ncol=3)

    #bottom: actual average score vs what nash says we should average
    bottom.axhline(0, color="#dee2e6", lw=1)
    bottom.plot(s["n"], s["avg_score"], color="#264653", lw=2.2, label="Actual avg score")
    if theory is not None:
        bottom.axhline(theory[0] - theory[2], color="#264653", lw=1.5, ls="--",
                       label=f"Theoretical expected score ({theory[0] - theory[2]:+.2f})")
    else:
        bottom.plot(s["n"], s["avg_expected"], color="#264653", lw=1.5, ls="--",
                    label="Nash-expected avg score")
    bottom.set_ylabel("Avg score per round")
    bottom.set_xlabel("Round")
    bottom.legend(loc="upper right", frameon=False)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#f1f3f5")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig, axes


#simulated games: both players follow the program for both stages
#stage 1 picks a display using the nash mix (rp, rs, ps each 1/3), stage 2 flips the weighted coin
def simulate(n_rounds, path=LOG_PATH, seed=None):
    rng = np.random.default_rng(seed)
    displays, V = stage1_game()
    mix, _, _ = solve_zero_sum(V)
    mix = np.clip(mix, 0, None) / np.clip(mix, 0, None).sum()
    for _ in range(n_rounds):
        mine = displays[rng.choice(9, p=mix)]
        theirs = displays[rng.choice(9, p=mix)]
        me = recommend(mine, theirs, rng)
        them = recommend(theirs, mine, rng)
        log_round(mine, theirs, me["keep_shape"], them["keep_shape"], me["value"], path)


if __name__ == "__main__":
    args = sys.argv[1:]
    theory = None
    if args[:1] == ["--demo"]:
        from theory import round_odds, nash_keep
        n = int(args[1]) if len(args) > 1 else 300
        if os.path.exists(LOG_PATH):
            os.remove(LOG_PATH)                   #start the simulation fresh
        simulate(n, seed=3350)
        _, V = stage1_game()
        mix, _, _ = solve_zero_sum(V)
        theory = round_odds(mix, mix, nash_keep)  #same numbers as the bar chart
    plot_success(load_rounds(), save_path="success_rate.png", theory=theory)
    plt.show()