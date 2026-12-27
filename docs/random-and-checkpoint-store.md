# Seedable randomness and a pluggable checkpoint store

Two optional settings were added at the request of a caller that resumes runs after a crash (work order R1). Default behaviour is unchanged.

- `random: () => number` (default `Math.random`). Every random choice in `genetic-algorithm.js` (selection, mate choice, shuffle, mutate or crossover) and `index.js` (`mutateNumber`, `mutateNumberLog`, `mutateOptions`, property crossover) and the generated candidate ids use it. A caller can seed it per generation, so a resumed generation draws the same candidates and finished jobs can be reused.
- `checkpointStore: { read(): Promise<object|undefined>, write(obj): Promise<void> }`. When given, `evolve` reads the saved state from it at the start and writes the state after every generation; `checkpointFile` is then not touched. Without it `checkpointFile` works as before.

Why: all randomness was `Math.random()` (a resumed generation could not repeat the same candidates) and the checkpoint could only be a local file (no hook for a blob store).

Tests: `test/random-and-store.js` (no TensorFlow).
