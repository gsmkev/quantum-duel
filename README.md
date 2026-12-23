# Quantum duel

Every night, a variational quantum classifier and a small neural network learn the same new dataset. This repository plays the round, keeps the score and draws both models while they train.

![Both decision fields training side by side, next to the running score](duel.webp)

## The rules

| | Quantum | Classical |
|:--|:--|:--|
| Model | 2 qubits, 5 data re-uploading layers | 1 hidden layer, 10 tanh units |
| Trainable parameters | 41 | 41 |
| Training | Adam, 150 steps, learning rate 0.05 | the same |
| Data | 160 points to train, 2,000 to test | the same |

- The round number seeds the dataset, its noise and its rotation. The shapes take turns: moons, rings, spirals and checkers.
- Each model trains from 3 random starts, and its score is the average test accuracy.
- A gap under half a percentage point is a tie.

The first 31 rounds were played in one go to set the baseline. After that, one round is added each night. All results are in [`history.json`](history.json).

## The first 31 rounds

| Data | Quantum | Classical | Wins: quantum, classical, tie |
|:--|--:|--:|:--|
| Moons | 97.4% | 96.7% | 4, 0, 4 |
| Rings | 97.7% | 97.4% | 3, 0, 5 |
| Spirals | 98.9% | 97.8% | 5, 0, 3 |
| Checkers | 88.5% | 89.2% | 0, 5, 2 |

## How to read this

This is not evidence of quantum advantage. The circuit runs on a simulator, two qubits are easy to simulate, and the problems are small. The quantum model is a sum of sines and cosines of its inputs, which suits curved shapes. The hyperparameters were set once and are not tuned for either model. What the duel shows is how two different kinds of model behave with the same budget.

## Run it

```bash
pip install -r requirements.txt
python duel.py              # play the next round and redraw the image
python duel.py --rounds 5   # play several
```

## Reference

A. Pérez-Salinas, A. Cervera-Lierta, E. Gil-Fuster and J. I. Latorre, "Data re-uploading for a universal quantum classifier," *Quantum* 4, 226 (2020).

Code under the MIT license. The font, Hanken Grotesk, is under the [SIL Open Font License](fonts/OFL.txt).
