"""Quantum against classical, one new dataset per round.

Both models have 41 trainable parameters, the same optimizer, the same number
of steps and the same data. Each round draws a new 2D classification problem
from the round number, so every result can be reproduced.

    python duel.py            play the next round and redraw duel.webp
    python duel.py --rounds 5
"""
import argparse
import json
from pathlib import Path

import autograd.numpy as anp
import numpy as np
import pennylane as qml
from autograd import value_and_grad

HERE = Path(__file__).parent
HISTORY = HERE / "history.json"
QUBITS, LAYERS, HIDDEN = 2, 5, 10
STEPS, RATE, TRAIN, TEST, STARTS = 150, 0.05, 160, 2000, 3
TIE = 0.005  # accuracies closer than half a point count as a tie


def dataset(rng, kind, n):
    """Points in roughly [-1, 1]^2 with labels -1 and 1."""
    y = rng.integers(0, 2, n)
    if kind == "moons":
        t = rng.uniform(0, np.pi, n)
        x = np.where(y[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
        x = (x - [0.5, 0.25]) / 1.35
    elif kind == "rings":
        t, r = rng.uniform(0, 2 * np.pi, n), np.where(y == 0, 0.32, 0.82)
        x = np.c_[r * np.cos(t), r * np.sin(t)]
    elif kind == "spirals":
        t = np.sqrt(rng.uniform(0.02, 1, n))
        a = 3.6 * t + np.pi * y
        x = np.c_[t * np.cos(a), t * np.sin(a)] * 0.95
    else:  # checkers
        x = rng.uniform(-0.95, 0.95, (n, 2))
        y = (x[:, 0] * x[:, 1] > 0).astype(int)
    return x, 2 * y - 1


def problem(round_number):
    rng = np.random.default_rng(round_number)
    kind = ["moons", "rings", "spirals", "checkers"][(round_number - 1) % 4]
    noise, angle = rng.uniform(0.06, 0.16), rng.uniform(0, 2 * np.pi)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    sets = []
    for n in (TRAIN, TEST):
        x, y = dataset(rng, kind, n)
        sets.append(((x + rng.normal(0, noise, x.shape)) @ turn.T, y))
    return kind, sets


device = qml.device("default.qubit", wires=QUBITS)


@qml.qnode(device, interface="autograd", diff_method="backprop")
def circuit(weights, x):
    """Data re-uploading: every layer encodes the point again before entangling."""
    for layer in range(LAYERS):
        for q in range(QUBITS):
            w = weights[layer, q]
            qml.RY(w[0] * x[:, q] + w[1], wires=q)
            qml.RZ(w[2] * x[:, 1 - q] + w[3], wires=q)
        qml.CZ(wires=[0, 1])
    return qml.expval(qml.PauliZ(0) @ qml.PauliZ(1))


def quantum(p, x):
    return 2.0 * circuit(p[:-1].reshape(LAYERS, QUBITS, 4), x) + p[-1]


def classical(p, x):
    w, b, v, c = p[:2 * HIDDEN].reshape(2, HIDDEN), p[2 * HIDDEN:3 * HIDDEN], p[3 * HIDDEN:4 * HIDDEN], p[-1]
    return anp.dot(anp.tanh(anp.dot(x, w) + b), v) + c


MODELS = {"quantum": quantum, "classical": classical}
SIZE = QUBITS * LAYERS * 4 + 1
assert SIZE == 4 * HIDDEN + 1


def train(model, x, y, rng, keep=False):
    """Adam on the logistic loss. Returns the parameters after each step if keep is set."""
    p = rng.normal(0, 1, SIZE)
    grad = value_and_grad(lambda p: anp.mean(anp.log(1 + anp.exp(-y * model(p, x)))))
    m, v, path = np.zeros(SIZE), np.zeros(SIZE), [p]
    for t in range(1, STEPS + 1):
        loss, g = grad(p)
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        p = p - RATE * m / (1 - 0.9**t) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
        if keep:
            path.append(p)
    return loss, p, path


def accuracy(model, p, x, y):
    return float(np.mean(np.sign(model(p, x)) == y))


def play(number):
    kind, ((x, y), (xt, yt)) = problem(number)
    result, paths = {"round": number, "data": kind}, {}
    for index, (name, model) in enumerate(MODELS.items()):
        scores = []
        for start in range(STARTS):
            keep = start == 0
            _, p, path = train(model, x, y, np.random.default_rng([number, index, start]), keep)
            scores.append(accuracy(model, p, xt, yt))
            if keep:
                paths[name] = path
        result[name] = round(float(np.mean(scores)), 4)
    gap = result["quantum"] - result["classical"]
    result["winner"] = "tie" if abs(gap) < TIE else "quantum" if gap > 0 else "classical"
    return result, paths, (x, y)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--redraw", action="store_true", help="draw the last round again")
    parser.add_argument("--no-image", action="store_true")
    options = parser.parse_args()
    history = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
    if options.redraw:
        _, paths, data = play(len(history))
    for _ in range(0 if options.redraw else options.rounds):
        result, paths, data = play(len(history) + 1)
        history.append(result)
        print(result, flush=True)
    HISTORY.write_text("[\n" + ",\n".join("  " + json.dumps(r) for r in history) + "\n]\n")
    if not options.no_image:
        from render import render
        render(history, paths, data, MODELS, HERE / "duel.webp")
