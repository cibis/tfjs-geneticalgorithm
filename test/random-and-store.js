// Tests for the `random` and `checkpointStore` settings. No TensorFlow is needed.
var assert = require('assert');
var fs = require('fs');
var os = require('os');
var path = require('path');
var gaFactory = require('../genetic-algorithm.js');
var indexPath = require.resolve('../index.js');
var gaPath = require.resolve('../genetic-algorithm.js');

function mulberry32(a) {
    return function () {
        a |= 0; a = a + 0x6D2B79F5 | 0;
        var t = Math.imul(a ^ a >>> 15, 1 | a);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
}

function buildApi(opts) {
    delete require.cache[indexPath];
    var T = require('../index.js');
    return T(Object.assign({
        parameterMutationFunction: p => p || { x: 0.5 },
        modelBuilderFunction: () => ({}),
        modelTrainingFuction: async p => ({ validationLoss: 1 + (p.x || 0), phenotype: p }),
        populationSize: 6
    }, opts));
}

async function runGa(random) {
    var cfg = {
        populationSize: 8,
        population: [{ v: 1 }, { v: 2 }, { v: 3 }, { v: 4 }],
        mutationFunction: async p => { p.v = p.v + 1; return p; },
        crossoverFunction: async (a, b) => [a, b],
        fitnessFunction: p => p.v
    };
    if (random) cfg.random = random;
    var ga = gaFactory(cfg);
    await ga.evolve();
    await ga.evolve();
    return ga.population();
}

describe('random setting', function () {
    var origLog;
    before(function () { origLog = console.log; console.log = () => { }; });
    after(function () { console.log = origLog; });

    it('the same seeded random gives the same population evolution, ids included', async function () {
        var a = await runGa(mulberry32(42));
        var b = await runGa(mulberry32(42));
        assert.deepStrictEqual(a, b);
        var c = await runGa(mulberry32(7));
        assert.notDeepStrictEqual(a, c);
    });

    it('is called by selection and the default Math.random is not', async function () {
        var real = Math.random, calls = 0, mine = 0;
        Math.random = function () { calls++; return real(); };
        try {
            await runGa(function () { mine++; return real(); });
        } finally { Math.random = real; }
        assert.ok(mine > 0);
        assert.strictEqual(calls, 0);
    });

    it('without it Math.random is used', async function () {
        var real = Math.random, calls = 0;
        Math.random = function () { calls++; return real(); };
        try { await runGa(); } finally { Math.random = real; }
        assert.ok(calls > 0);
    });

    it('mutation helpers and crossover use it', function () {
        function run(seed) {
            var api = buildApi({ random: mulberry32(seed) });
            return [api.mutateNumber(5, false, 2, false, 0, 10), api.mutateNumberLog(0.01, 3, 0.00001, 0.1),
                api.mutateOptions('a', ['a', 'b', 'c', 'd', 'e'])];
        }
        assert.deepStrictEqual(run(3), run(3));
        var real = Math.random, calls = 0;
        Math.random = function () { calls++; return real(); };
        try { run(3); } finally { Math.random = real; }
        assert.strictEqual(calls, 0);
    });

    it('a seeded full evolve gives the same result twice', async function () {
        async function run() {
            // the mutation function draws from the same seeded source through the API
            var o = buildApi({
                random: mulberry32(11),
                parameterMutationFunction: function (p) {
                    p = p || { x: 5 };
                    p.x = o.mutateNumber(p.x, false, 3, false, 0, 10);
                    return p;
                },
                modelTrainingFuction: async p => ({ validationLoss: Math.abs(p.x - 7) + 0.01, phenotype: p })
            });
            var best = await o.evolve(3, 0);
            return { x: best.x, id: best._id };
        }
        assert.deepStrictEqual(await run(), await run());
    });
});

describe('checkpointStore setting', function () {
    var origLog;
    before(function () { origLog = console.log; console.log = () => { }; });
    after(function () { console.log = origLog; });

    function memoryStore() {
        var s = { data: undefined, reads: 0, writes: 0 };
        s.read = async function () { s.reads++; return s.data === undefined ? undefined : JSON.parse(JSON.stringify(s.data)); };
        s.write = async function (o) { s.writes++; s.data = JSON.parse(JSON.stringify(o)); };
        return s;
    }

    it('is read at start and written after every generation; checkpointFile is unused', async function () {
        var file = path.join(os.tmpdir(), 'ga-store-unused-' + process.pid + '.json');
        try { fs.unlinkSync(file); } catch (e) { }
        var store = memoryStore();
        var evals = 0;
        var mk = () => buildApi({
            checkpointStore: store, checkpointFile: file,
            modelTrainingFuction: async p => { evals++; return { validationLoss: Math.random() + 0.05, phenotype: p }; }
        });
        var first = await mk().evolve(3, 0);
        assert.strictEqual(store.reads, 1);
        assert.strictEqual(store.writes, 3);
        assert.strictEqual(store.data.generation, 3);
        assert.ok(!fs.existsSync(file) && !fs.existsSync(file + '.tmp'));
        var before = evals;
        var second = await mk().evolve(3, 0);   // resumed from the store: nothing to run
        assert.strictEqual(evals, before);
        assert.ok(second.validationLoss <= first.validationLoss);
        await mk().evolve(5, 0);
        assert.strictEqual(store.data.generation, 5);
        assert.ok(!fs.existsSync(file));
    });

    it('a store that has nothing yet starts from generation 0', async function () {
        var store = memoryStore();
        await buildApi({ checkpointStore: store }).evolve(2, 0);
        assert.strictEqual(store.data.generation, 2);
    });

    it('without a store checkpointFile still works as before', async function () {
        var file = path.join(os.tmpdir(), 'ga-store-default-' + process.pid + '.json');
        try { fs.unlinkSync(file); } catch (e) { }
        await buildApi({ checkpointFile: file }).evolve(2, 0);
        assert.strictEqual(JSON.parse(fs.readFileSync(file)).generation, 2);
        fs.unlinkSync(file);
    });
});
