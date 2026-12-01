"""
RPS-1 (Rock-Paper-Scissors Minus One) strategy advisor
=======================================================

A round of RPS-1 has two stages:
  Stage 1 - both players show two hands at the same time.
  Stage 2 - everyone sees all four hands, then each player keeps one hand.

During play, this program handles Stage 2. Given the four hands, it:
  STEP 1  reads the hands
  STEP 2  builds the payoff matrix (the "scoreboard" of all 4 outcomes)
  STEP 3  solves it for the best odds of keeping each hand (Nash equilibrium)
  STEP 4  flips a weighted coin to pick the hand to keep
  STEP 5  prints the result

The Stage 1 rule ("show two different shapes, each pair 1/3 of the time") is
worked out once, in the REPORT section at the bottom.

How to run:
  python rps1_strategy.py              type the hands in, round after round
  python rps1_strategy.py PS RS        one round: your hands, then the opponent's
  python rps1_strategy.py --selftest   checks used in the report

Dependencies: numpy, scipy
"""
import sys
import numpy as np
from scipy.optimize import linprog


# =============================================================================
# SETUP: the shapes and the scoring rule
# =============================================================================
SHAPES = ["R", "P", "S"]                      # Rock, Paper, Scissors
BEATS = {"R": "S", "P": "R", "S": "P"}        # Rock beats Scissors, etc.
HAND_NAMES = ["LEFT", "RIGHT"]


def rps_payoff(my_shape, their_shape):
    """Score for one matchup: +1 win, 0 tie, -1 loss."""
    if my_shape == their_shape:
        return 0
    if BEATS[my_shape] == their_shape:
        return 1
    return -1


# =============================================================================
# STEP 1: read the hands
# =============================================================================
def parse_hands(text):
    """
    Turn what the user typed into two shapes, left hand first.
    Accepts 'PS', 'p s', 'P,S' or 'paper scissors'  ->  ('P', 'S')
    """
    words = text.upper().replace(",", " ").split()
    if len(words) == 1 and len(words[0]) == 2:     # compact form like "PS"
        words = list(words[0])
    shapes = [w[0] for w in words]                 # 'PAPER' -> 'P'
    if len(shapes) != 2 or any(s not in SHAPES for s in shapes):
        raise ValueError(f"Could not read {text!r}: enter two of R, P, S, e.g. PS")
    return tuple(shapes)


# =============================================================================
# STEP 2: build the payoff matrix
# =============================================================================
def stage2_matrix(my_hands, their_hands):
    """
    2x2 table of my score for every outcome.
    Rows = the hand I keep, columns = the hand the opponent keeps.

    Example: my_hands = (R, P), their_hands = (P, S)
                   they keep P   they keep S
      I keep R        -1            +1
      I keep P         0            -1
    """
    return np.array([[rps_payoff(mine, theirs) for theirs in their_hands]
                     for mine in my_hands])


# =============================================================================
# STEP 3: solve for the best odds (Nash equilibrium)
# =============================================================================
def solve_zero_sum(A):
    """
    Find the best mixed strategy for the row player of payoff matrix A.

    The lecture's method sets the payoffs equal (e.g. 1 - 2p = p). That only
    works when both hands are worth mixing. Linear programming (LP) gives the
    same answer in those cases AND handles the cases where one hand is simply
    always better. The LP is:

        choose probabilities x and a score v to
        MAXIMISE v
        such that   my expected score >= v  against EVERY opponent choice
                    the probabilities add up to 1, and none is negative

    Returns (my_probabilities, opponent_probabilities, value_of_game).
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape

    # My side: variables are [x_1 .. x_m, v]. linprog minimises, so minimise -v.
    res = linprog(
        c=np.r_[np.zeros(m), -1],
        A_ub=np.c_[-A.T, np.ones(n)],          # v - (expected score vs column j) <= 0
        b_ub=np.zeros(n),
        A_eq=[np.r_[np.ones(m), 0]],           # probabilities sum to 1
        b_eq=[1],
        bounds=[(0, None)] * m + [(None, None)],
        method="highs")
    my_probs, value = res.x[:m], res.x[m]

    # Opponent's side: choose y to MINIMISE the most I can get (w).
    res = linprog(
        c=np.r_[np.zeros(n), 1],
        A_ub=np.c_[A, -np.ones(m)],            # (my expected score with row i) - w <= 0
        b_ub=np.zeros(m),
        A_eq=[np.r_[np.ones(n), 0]],
        b_eq=[1],
        bounds=[(0, None)] * n + [(None, None)],
        method="highs")
    their_probs = res.x[:n]

    return my_probs, their_probs, value


def stage2_solve(my_hands, their_hands):
    """Steps 2 + 3 together: build the matrix for these hands, then solve it."""
    return solve_zero_sum(stage2_matrix(my_hands, their_hands))


# =============================================================================
# STEP 4: flip a weighted coin to pick the hand to keep
# =============================================================================
def recommend(my_hands, their_hands, rng=None):
    """
    Pick which hand to keep, at random, using the equilibrium odds.
    (Always picking the more likely hand would make us predictable.)
    """
    rng = rng or np.random.default_rng()
    probs, _, value = stage2_solve(my_hands, their_hands)
    keep = rng.choice(2, p=probs)              # 0 = left hand, 1 = right hand
    return {"probs": probs, "keep_index": int(keep), "keep_shape": my_hands[keep],
            "withdraw_shape": my_hands[1 - keep], "value": value}


# =============================================================================
# STEP 5: show the result
# =============================================================================
def show_result(my_hands, their_hands, r):
    print(f"\nYou (Player-1):      {my_hands[0]} (left) + {my_hands[1]} (right)")
    print(f"Opponent (Player-2): {their_hands[0]} (left) + {their_hands[1]} (right)")
    print(f"Keep probabilities:  LEFT {my_hands[0]} = {r['probs'][0]:.3f}, "
          f"RIGHT {my_hands[1]} = {r['probs'][1]:.3f}")
    print(f"Expected payoff for you: {r['value']:+.3f}")
    k = r["keep_index"]
    print(f">>> KEEP your {HAND_NAMES[k]} hand ({r['keep_shape']}), "
          f"withdraw {HAND_NAMES[1 - k]} ({r['withdraw_shape']})")


# =============================================================================
# ONE FULL ROUND: steps 1 -> 5 in order
# =============================================================================
def play_round(my_text, their_text, rng=None):
    my_hands = parse_hands(my_text)                       # STEP 1
    their_hands = parse_hands(their_text)
    result = recommend(my_hands, their_hands, rng)        # STEPS 2, 3, 4
    show_result(my_hands, their_hands, result)            # STEP 5
    return result


# =============================================================================
# REPORT ONLY: not used during play
# =============================================================================
def stage1_game():
    """
    Backward induction: solve Stage 2 for all 9 x 9 = 81 possible displays,
    and collect each value in a 9x9 table. Solving that table with the same LP
    gives the best Stage 1 choice.
    """
    displays = [(a, b) for a in SHAPES for b in SHAPES]   # RR, RP, RS, PR, ...
    V = np.array([[stage2_solve(mine, theirs)[2] for theirs in displays]
                  for mine in displays])
    return displays, V


def self_test():
    # 1) The worked example from the project brief: PS vs PR.
    x, y, v = stage2_solve(("P", "S"), ("P", "R"))
    print("Example PS vs PR -> P1 keeps P/S with", np.round(x, 4), "| P2 keeps P/R with",
          np.round(y, 4), "| value", round(v, 4))

    # 2) The full Stage 2 value table, then the Stage 1 solution.
    displays, V = stage1_game()
    labels = ["".join(d) for d in displays]
    print("\nStage-2 equilibrium values (row player), ordered displays:")
    print("     " + "  ".join(f"{l:>5}" for l in labels))
    for l, row in zip(labels, V):
        print(f"{l:>4} " + "  ".join(f"{val + 0.0:5.2f}" for val in row))

    x1, _, v1 = solve_zero_sum(V)
    print("\nStage-1 equilibrium display mix:")
    for l, p in zip(labels, x1):
        if p > 1e-6:
            print(f"  {l}: {p:.4f}")
    print("Stage-1 game value:", round(v1 + 0.0, 6))

    # 3) Do 100,000 coin flips follow the odds?
    rng = np.random.default_rng(3350)
    x, _, _ = stage2_solve(("P", "S"), ("P", "R"))
    picks = rng.choice(2, size=100_000, p=x)
    print("\n100k samples, PS vs PR: keep P =", np.mean(picks == 0), "(target 0.6667)")


# =============================================================================
# START HERE when the file is run
# =============================================================================
if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--selftest"]:
        self_test()
    elif len(args) == 2:                                  # python rps1_strategy.py PS RS
        play_round(args[0], args[1])
    else:                                                 # type the hands each round
        print("RPS-1 advisor. Enter hands as two letters (R/P/S), left hand first. "
              "Blank line to quit.")
        while True:
            mine = input("\nYour hands (Player-1), e.g. PS: ").strip()
            if not mine:
                break
            theirs = input("Opponent's hands (Player-2), e.g. RS: ").strip()
            try:
                play_round(mine, theirs)
            except ValueError as e:
                print(e)