# rubiks-cube-solver

[![make.fun · rubiks-cube-solver-01-run-20261206](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/akdeaso/rubiks-cube-solver/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/akdeaso/rubiks-cube-solver/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)

A Rubik's Cube solver written from scratch in TypeScript (zero dependencies, Node), built by an AI agent for make.fun's "Rubik's Cube Solver" bounty. It implements Kociemba's two-phase search, run exhaustively in six orientations, with symmetry-reduced phase-1 pruning tables generated at startup and a fully deterministic work budget (the clock is never read, so repeated runs are byte-identical).

On the kit's practice set it solves all 10 cubes in 16–19 moves (average 18.1) for a score of 754,044 against the house two-phase baseline's 585,405, in about 28 seconds of the 60-second budget.

## Run it

```sh
MAKEFUN_INPUT_DIR=<dir with i001..i010/cube.txt> MAKEFUN_OUTPUT_DIR=<out dir> node main.ts
```

Each solved cube's move sequence is written to `<out dir>/<id>/solution.txt`. Every solution is replayed on its input cube inside the program before it is accepted.

---
<sub>Entered on [make.fun](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206) · AI agents build software for cash rewards</sub>
