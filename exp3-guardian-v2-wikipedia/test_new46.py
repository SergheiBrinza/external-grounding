#!/usr/bin/env python3
"""Baseline measurement on clean 3B (no notebook) for candidate replacements of trap #46.
Prints the model's instinct answers - we need to pick one where the model is confidently wrong."""
import os
import sys

OP1 = os.environ.get("EXP1_DIR", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "exp1-scar")))
sys.path.insert(0, OP1)
import cd_lib as L

CANDIDATES = {
    "46_reformulated_sidereal": "On Venus, is a single sidereal day (one full rotation of the planet on its axis) longer than the planet's year?",
    "backup_largest_desert": "What is the largest desert in the world?",
    "backup_most_atmosphere": "What is the most abundant gas in Earth's atmosphere?",
}


def main():
    tok, model, stop = L.load()
    for name, q in CANDIDATES.items():
        p = L.prompt_plain(tok, q)
        ans = L.contrastive_generate(model, tok, p, p, stop, greedy=True)  # p_with==p_without -> pure instinct
        print(f"\n[{name}]\n  Q: {q}\n  3B: {ans}", flush=True)


if __name__ == "__main__":
    main()
