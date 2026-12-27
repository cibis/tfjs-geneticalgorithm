# tfjs-geneticalgorithm

Evolve and optimize TensorFlow.js models (and any other task you can score) with a genetic algorithm. Forked from [panchishin/geneticalgorithm](https://github.com/panchishin/geneticalgorithm).

The GA mutates and recombines model designs (layers, units, activation, optimizer, learning rate, ...), trains each candidate, keeps the best and repeats. Training a population is slow, so the original code was extended to run it asynchronously and distributed.

![Best loss per generation of a real run](docs/images/evolution.png)

## Contents
[Execution modes](#execution-modes) · [Quick start](#quick-start) · [Configuration](#configuration) · [Mutation helpers](#mutation-helpers) · [Distributed training](#distributed-training) · [Tests](#tests) · [Changelog](#changelog)

## Execution modes

![The four execution modes](docs/images/execution-modes.png)

| Mode | Where training runs | Example (Boston housing) |
|---|---|---|
| Single thread | in the GA process | `node examples\boston-housing\run-basic.js` |
| Node.js workers | `worker_threads` | `node examples\boston-housing\run-workers.js` |
| Local queue | Python or Node workers on RabbitMQ, as local processes or in docker | `worker_local_starter.js`, see [Distributed training](#distributed-training) |
| Kubernetes Job | Python or Node worker pods on RabbitMQ (minikube) | `node examples\boston-housing\run-kubernetes.js` |

Winning models are stored in `_runtime\best` and can be tried with `node examples\boston-housing\run-best-saved-models.js`. The Jena weather examples (`examples\jena-weather`) are much slower; the Kubernetes one uses the Python worker.

## Quick start

```js
var TFJSGeneticAlgorithmConstructor = require('tfjs-geneticalgorithm')
var ga = TFJSGeneticAlgorithmConstructor({
    populationSize: 100,
    baseline: 24,                                // candidates with a worse loss are dropped
    tensors: new DataService.DataSetSources(     // data comes from an HTTP data service, see examples\example-data-service.js
        new DataService.DataSetSource("127.0.0.1", "/boston-housing-training", "3000", "boston-housing-training", 333),
        new DataService.DataSetSource("127.0.0.1", "/boston-housing-validation", "3000", "boston-housing-validation", 173)
    ),
    parameterMutationFunction: (old) => newDesign,   // build a new design from an old one (undefined for the first)
    modelBuilderFunction: (design) => model          // build the tfjs model of a design
})

var best = await ga.evolve(5);                   // 5 generations, returns the best design
best = await ga.cloneCompete(best, 100);         // optional: retrain 100 copies and keep the best
```

## Configuration

| Setting | Meaning |
|---|---|
| `populationSize`, `baseline`, `validationSplit` | population, loss limit for survivors, share of the training data held back for early stopping |
| `modelAbortThreshold`, `modelTrainingTimeThreshold` | epochs without improvement before a training stops, time limit in seconds (0 = none) |
| `baseMutationLevel`, `elitesMutationLevel` | chance that each setting is mutated (default 0.9, and 0.5 in the final "elites" rounds) |
| `parallelProcessing`, `parallelism`, `modelTrainingFuction` | distributed training: number of parallel jobs and the function that sends a job to a worker |
| `checkpointFile` | state is saved after every generation and resumed on the next start. Delete the file to start fresh |
| `random` | optional `() => number` in [0,1) used for every random choice (selection, mutation, crossover, the `mutate*` helpers, candidate ids). Default `Math.random`. Pass a seeded function (for example one seeded per generation) to make a run repeatable |
| `checkpointStore` | optional `{ read(): Promise<object\|undefined>, write(obj): Promise<void> }` used instead of `checkpointFile` when given, for example to keep the checkpoint in a blob store. `read` returns the last saved object or `undefined`; `write` gets the whole state after every generation |
| `limitCopies` | `true`: keep each survivor once and refill at least half of the population with new designs (default `false`) |

`limitCopies` helps most when the score has no luck in it (rule based simulations). When training involves luck, keep about a third of the budget for retraining finalists with `cloneCompete`.

## Mutation helpers

```js
parameterMutationFunction: (old) => !old ? randomDesign() : {
    // step 2, whole numbers, above 0, between 1 and 10
    hiddenLayers: ga.mutateNumber(old.hiddenLayers, true, 2, true, 1, 10),
    // multiply or divide by up to 3, between 0.00001 and 0.1
    learningRate: ga.mutateNumberLog(old.learningRate, 3, 0.00001, 0.1),
    activation: ga.mutateOptions(old.activation, ga.ACTIVATIONS)
}
```
Always set a minimum and a maximum, keep steps at about 10-20% of the range, and use `mutateNumberLog` for settings where the order of magnitude matters, such as the learning rate. Start from varied designs rather than copies of one.

## Distributed training

Jobs travel through RabbitMQ. A job is acknowledged only after it is answered, so the job of a worker that dies is given to another worker, and a job that keeps killing its workers is dropped as failed after 3 attempts. A Node worker thread that dies is retried the same way. Answer queues are deleted after use.

**Local workers** (`distributed-training\kubernetes\worker_local_starter.js`): start RabbitMQ with port 30000 published, then a worker, for example `JOB_NAME=tfjsjob RABBITMQ_HOST=127.0.0.1 RABBITMQ_PORT=30000 python worker-start.py` in `distributed-training\kubernetes\docker\python_worker`. The starter reads `RABBITMQ_HOST` and `RABBITMQ_PORT` (default `localhost:30000`). Pass `"python"` as the fourth `WorkerTraining` argument for the Python worker (a Keras model built by your own `buildModel.py`, see `examples\jena-weather`).

**Kubernetes** (minikube and docker):
```
kubectl apply -f distributed-training\kubernetes\rabbitmq
kubectl port-forward service/rabbitmq-service 30000:5672

cd distributed-training\kubernetes\docker\worker          # JavaScript worker
docker build -t tfjs-ks-worker .
cd ..\python_worker                                          # Python worker
docker build -t tfjs-ks-python-worker .

minikube image load tfjs-ks-worker:latest
minikube image load tfjs-ks-python-worker:latest

cd distributed-training\kubernetes
kubectl apply -f pv-claim.yml
kubectl apply -f pv-volume.yml
```
`WorkerTraining` (`worker_starter.js`) creates a Job whose pods match `parallelism`, sends jobs to RabbitMQ and deletes the Job when evolution is done. The RabbitMQ manifest raises `consumer_timeout` to 7 days: RabbitMQ requeues a job that is not acknowledged within 30 minutes by default, which would break long trainings. If you use your own broker, set `consumer_timeout = 604800000` there (RabbitMQ 4 does not accept it as a queue argument). The images do not pin TensorFlow or RabbitMQ versions.

## Tests

```
npm test                  # GA, mutation, worker threads and neural network tests (no external services)
npm run test:python       # Python worker unit tests (needs python, tensorflow, pika)
npm run test:integration  # real RabbitMQ and workers in docker (MODE=...)
npm run test:k8s          # RabbitMQ and workers as pods in minikube (MODE=python|node)
```
| Suite | What it covers |
|---|---|
| `test/random-and-store.js` | seeded `random` gives the same evolution, `checkpointStore` read and write, defaults unchanged |
| `test/fixes.js` | selection, crossover, ids, parallel slots, failed evaluations, checkpoint, optional TensorFlow, `limitCopies`, mutation helpers, worker-thread retry |
| `test/neural-network.js` | real tfjs models evolved in-process and with worker threads; the stored best model is loaded and predicts the formula |
| `test_worker.py` | Python worker: batching, early stopping, job retry and give-up, reconnect loop, real trainings |
| `test/integration/integration.js` | RabbitMQ in docker with `MODE=python-local`, `python-docker` or `node-docker`: training, failed models, 6 parallel jobs, queue cleanup, a worker killed mid-job, a job that kills every worker, a full GA run |
| `test/integration/k8s.js` | minikube with `MODE=python` or `node`: Job and pods, the same scenarios, deleting a running pod, `stopJob` |

```
MODE=node-docker npm run test:integration
MODE=python npm run test:k8s    # minikube must be running and the images built (`python` or `node`)
# PowerShell: $env:MODE = "node-docker"; npm run test:integration
```

## Changelog

**1.1.0**
- Fixed selection (a worse candidate could win), crossover (barely mixed the parents and evaluated a child it threw away), parallel slots, failed and lost jobs, shared candidate ids and ids of stored models, and the Python worker (training length, data batching, early stopping, memory)
- Jobs are acknowledged after they are answered in both workers, so a dead worker's job is redone; RabbitMQ queues no longer pile up
- Added `checkpointFile`, `limitCopies` and `mutateNumberLog`; mutation steps are limited to the range and values start inside it
- TensorFlow is loaded only when used
- Unit, neural network, integration and minikube tests

**Feb 09 2025** Jena weather example, Kubernetes only: support for TensorFlow Python workers.

**Jan 19 2025** Model input data switched to `DataSet`; Jena weather example added.
