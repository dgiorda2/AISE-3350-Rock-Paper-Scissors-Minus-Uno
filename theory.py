#theoretical outcomes for RPS, from just the nash odds
#where the opponent follows the program's recommendations, and where the opponent plays randomly 

import numpy as np
import matplotlib.pyplot as plt
from rps1_strategy import SHAPES, stage2_matrix, stage2_solve, stage1_game, solve_zero_sum

ORDERED = [(a, b) for a in SHAPES for b in SHAPES]


#chance of win / tie / loss for one matchup, given both players' keep odds
def outcome_odds(mine, theirs, x, y):
    A = stage2_matrix(mine, theirs)
    joint = np.outer(x, y)                    #chance of each (my keep, their keep) pair
    return joint[A == 1].sum(), joint[A == 0].sum(), joint[A == -1].sum()


#win / tie / loss over a whole round, averaged over both players' stage 1 choices
def round_odds(my_stage1, their_stage1, their_stage2):
    total = np.zeros(3)
    for i, mine in enumerate(ORDERED):
        for j, theirs in enumerate(ORDERED):
            weight = my_stage1[i] * their_stage1[j]
            if weight == 0:
                continue
            x, _, _ = stage2_solve(mine, theirs)          #we always follow the program
            y = their_stage2(mine, theirs)
            total += weight * np.array(outcome_odds(mine, theirs, x, y))
    return total


def nash_keep(mine, theirs):
    return stage2_solve(mine, theirs)[1]                  #opponent's equilibrium odds


def random_keep(mine, theirs):
    return np.array([0.5, 0.5])


if __name__ == "__main__":
    #stage 1 nash mix over the 9 ordered displays
    _, V = stage1_game()
    nash_stage1, _, _ = solve_zero_sum(V)
    random_stage1 = np.full(9, 1 / 9)

    vs_nash = round_odds(nash_stage1, nash_stage1, nash_keep)
    vs_random = round_odds(nash_stage1, random_stage1, random_keep)

    for name, odds in [("vs nash opponent", vs_nash), ("vs random opponent", vs_random)]:
        w, t, l = odds
        print(f"{name:20s} win {w:.1%}  tie {t:.1%}  loss {l:.1%}  expected score {w - l:+.3f}")

    #draw
    fig, ax2 = plt.subplots(figsize=(8, 5.5))

    groups = ["Opponent plays Nash", "Opponent plays randomly"]
    data = np.array([vs_nash, vs_random]) * 100
    colors = ["#2a9d8f", "#adb5bd", "#e76f51"]
    names = ["Win", "Tie", "Loss"]
    xpos = np.arange(2)
    width = 0.26
    for k in range(3):
        bars = ax2.bar(xpos + (k - 1) * width, data[:, k], width, color=colors[k], label=names[k])
        ax2.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=10)
    ax2.set_xticks(xpos, groups)
    ax2.set_ylim(0, max(data.max() * 1.2, 60))
    ax2.set_ylabel("% of rounds (theoretical)")
    ax2.set_title("Theoretical outcome odds when Player One follows the program", loc="left")
    ax2.legend(frameon=False, ncol=3, loc="upper left")
    for g, odds in enumerate([vs_nash, vs_random]):
        ax2.text(g, -0.16 * ax2.get_ylim()[1], f"expected score {odds[0] - odds[2]:+.3f}",
                 ha="center", fontsize=10, color="#495057")
    ax2.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig("theory.png", dpi=150, bbox_inches="tight")
    print("Saved theory.png")
    plt.show()