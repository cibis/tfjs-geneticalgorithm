// Neural-network tests: the GA evolves real tfjs models, in-process and with worker threads.
// The data comes from a local HTTP service (test/integration/data-server.js): y = 2*x0 - x1 + noise,
// so the loss of "always predict the mean" is about 1.7 and a working model gets close to 0.
const assert = require('assert');
const fs = require('fs');
const tf = require('@tensorflow/tfjs-node');
const TFJS = require('../index');
const ModelStorage = require('../model-storage/current');
const DataService = require('../data-service');
const DataServer = require('./integration/data-server');
const WorkerStarter = require('../distributed-training/workers/worker_starter');
const utils = require('../utils');

const PORT = 3011, BASELINE_LOSS = 1.7;
var server;
const sources = () => new DataService.DataSetSources(
    new DataService.DataSetSource('127.0.0.1', '/syn-training', String(PORT), 'nn-test-training-' + process.pid, DataServer.CACHE_BATCH),
    new DataService.DataSetSource('127.0.0.1', '/syn-validation', String(PORT), 'nn-test-validation-' + process.pid, DataServer.CACHE_BATCH));

function build(p) {
    const m = tf.sequential();
    if (p.hiddenLayers > 0) {
        m.add(tf.layers.dense({ inputShape: [2], units: p.hiddenLayerUnits, activation: p.activation }));
        for (var i = 1; i < p.hiddenLayers; i++) m.add(tf.layers.dense({ units: p.hiddenLayerUnits, activation: p.activation }));
        m.add(tf.layers.dense({ units: 1 }));
    } else m.add(tf.layers.dense({ inputShape: [2], units: 1 }));
    m.compile({ optimizer: utils.optimizerBuilderFunction(p.optimizer, p.learningRate), loss: p.loss });
    return m;
}

function settings(extra) {
    var ga;
    const mutate = (old, step, lo, hi) => Math.min(hi, Math.max(lo, old + Math.round((Math.random() * 2 - 1) * step)));
    const opts = Object.assign({
        populationSize: 6, validationSplit: 0.2, modelAbortThreshold: 10, tensors: sources(),
        parameterMutationFunction: old => !old
            ? { epochs: 10, batchSize: 16, learningRate: 0.02, hiddenLayers: 1, hiddenLayerUnits: 8, activation: 'tanh', optimizer: 'adam', loss: 'meanSquaredError' }
            : Object.assign({}, old, {
                epochs: mutate(old.epochs, 5, 5, 20), hiddenLayers: mutate(old.hiddenLayers, 1, 0, 3), hiddenLayerUnits: mutate(old.hiddenLayerUnits, 6, 2, 24),
                learningRate: Math.max(0.002, old.learningRate * (0.5 + Math.random())), activation: ga.mutateOptions(old.activation, ['relu', 'tanh', 'sigmoid']) }),
        modelBuilderFunction: build
    }, extra);
    ga = TFJS(opts);
    return ga;
}

describe('Neural network evolution', function () {
    this.timeout(300000);
    var origLog;
    before(async function () { server = await DataServer.start(PORT); origLog = console.log; if (!process.env.NN_VERBOSE) console.log = () => { }; });
    after(function () { console.log = origLog; server.close(); });

    it('evolves a model that learns the data (in-process training)', async function () {
        const best = await settings().evolve(3, 0);
        assert.ok(isFinite(best.validationLoss));
        assert.ok(best.validationLoss < BASELINE_LOSS / 4, `loss ${best.validationLoss} is not clearly better than guessing the mean (${BASELINE_LOSS})`);
    });

    it('the stored best model can be loaded and predicts the formula', async function () {
        const best = await settings({ populationSize: 4 }).evolve(2, 0);
        const model = await ModelStorage.readModel(best._id);
        const out = model.predict(tf.tensor2d([[0.5, 0.5], [-1, 1], [1, -1]])).arraySync().map(r => r[0]);
        const want = [0.5, -3, 3];
        // loose: the point is that it is the trained network, not an untrained one
        out.forEach((v, i) => assert.ok(Math.abs(v - want[i]) < 1.5, `prediction ${v} vs ${want[i]}`));
    });

    it('a design whose training diverges (NaN) fails without stopping the run', async function () {
        var n = 0;
        const ga = settings({ parameterMutationFunction: old => ({ epochs: 3, batchSize: 16, learningRate: (n % 2) ? 0.02 : 1e12, hiddenLayers: 1, hiddenLayerUnits: 8, activation: 'relu', optimizer: (n++ % 2) ? 'adam' : 'sgd', loss: 'meanSquaredError' }) });
        const best = await ga.evolve(1, 0);
        assert.ok(isFinite(best.validationLoss));
    });

    it('cloneCompete retrains the same design several times and returns the best', async function () {
        const ga = settings();
        const r = await ga.cloneCompete({ epochs: 8, batchSize: 16, learningRate: 0.02, hiddenLayers: 1, hiddenLayerUnits: 8, activation: 'tanh', optimizer: 'adam', loss: 'meanSquaredError' }, 3);
        assert.ok(isFinite(r.validationLoss) && r.validationLoss < BASELINE_LOSS / 2, 'loss ' + r.validationLoss);
    });

    it('evolves a working model with worker threads (parallel training)', async function () {
        const worker = new WorkerStarter();
        const ga = settings({
            parallelProcessing: true, parallelism: 2,
            modelTrainingFuction: async function (phenotype, model) {
                await ModelStorage.writeModel(phenotype._id, model);
                const r = await worker.trainModel(phenotype, this.tensors, this.validationSplit, this.modelAbortThreshold, this.modelTrainingTimeThreshold);
                phenotype.epochs = r.phenotype.epochs;
                return { validationLoss: parseFloat(r.validationLoss) };
            }
        });
        const best = await ga.evolve(2, 0);
        assert.ok(best.validationLoss < BASELINE_LOSS / 4, 'loss ' + best.validationLoss);
    });
});
