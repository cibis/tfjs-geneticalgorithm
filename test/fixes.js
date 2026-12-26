// Tests for the GA / Node worker fixes (1-10, 21) and the new options (checkpointFile, limitCopies).
// No TensorFlow is needed: a stand-in training function is used throughout.
var assert = require('assert');
var fs = require('fs');
var os = require('os');
var path = require('path');
var Module = require('module');

var gaPath = require.resolve('../genetic-algorithm.js');
var indexPath = require.resolve('../index.js');
var gaFactory = require('../genetic-algorithm.js');
const sleep = ms => new Promise(r => setTimeout(r, ms));

// Builds the TFJS wrapper while capturing the config it hands to the core GA, so the callbacks can be called directly.
function build(opts) {
    var cfg, inst;
    delete require.cache[indexPath];
    var realExports = require.cache[gaPath].exports;
    require.cache[gaPath].exports = function (o) { cfg = o; return inst = realExports(o); };
    var T;
    try { T = require('../index.js'); } finally { require.cache[gaPath].exports = realExports; }
    var api = T(Object.assign({
        parameterMutationFunction: p => p || { x: Math.random() },
        modelBuilderFunction: () => ({}),
        modelTrainingFuction: async p => ({ validationLoss: 1, phenotype: p }),
        populationSize: 10
    }, opts));
    return { api, cfg, inst };
}

describe('GA fixes', function () {
    var origLog;
    before(function () { origLog = console.log; console.log = () => { }; });
    after(function () { console.log = origLog; });

    describe('1. selection (doesABeatBFunction)', function () {
        var cfg = build().cfg;
        var good = { validationLoss: 1 }, bad = { validationLoss: 9 }, failed = { validationLoss: NaN };
        it('returns booleans, not objects', function () {
            assert.strictEqual(cfg.doesABeatBFunction(good, bad), true);
            assert.strictEqual(cfg.doesABeatBFunction(bad, good), false);
        });
        it('a failed candidate loses to a working one', function () {
            assert.strictEqual(cfg.doesABeatBFunction(failed, good), false);
            assert.strictEqual(cfg.doesABeatBFunction(good, failed), true);
        });
    });

    describe('2 + 3 + 21. crossover', function () {
        it('takes each setting from either parent with equal probability', async function () {
            var cfg = build().cfg, N = 20000, mate = 0;
            for (var i = 0; i < N; i++) { var [c] = await cfg.crossoverFunction({ x: 'self' }, { x: 'mate' }); if (c.x === 'mate') mate++; }
            var share = mate / N;
            assert.ok(share > 0.47 && share < 0.53, 'share from mate was ' + share);
        });
        it('evaluates only the child that is kept', async function () {
            var n = 0, cfg = build({ modelTrainingFuction: async p => { n++; return { validationLoss: 1 }; } }).cfg;
            for (var i = 0; i < 200; i++) await cfg.crossoverFunction({ x: 1 }, { x: 2 });
            assert.strictEqual(n, 200);
        });
        it('every child has its own id, trained under that id', async function () {
            var seen = [], cfg = build({ modelTrainingFuction: async p => { seen.push(p._id); return { validationLoss: 1 }; } }).cfg;
            var pa = { x: 1, _id: 'parent-a' }, pb = { x: 2, _id: 'parent-b' };
            for (var i = 0; i < 50; i++) { var [a] = await cfg.crossoverFunction(Object.assign({}, pa), Object.assign({}, pb)); assert.notStrictEqual(a._id, 'parent-a'); }
            assert.strictEqual(new Set(seen).size, seen.length, 'duplicate ids');
        });
        it('mutation also trains under a fresh id', async function () {
            var seen = [], cfg = build({ modelTrainingFuction: async p => { seen.push(p._id); return { validationLoss: 1 }; } }).cfg;
            for (var i = 0; i < 20; i++) await cfg.mutationFunction({ x: 1, _id: 'same' });
            assert.ok(!seen.includes('same'));
            assert.strictEqual(new Set(seen).size, 20);
        });
    });

    describe('21b. a candidate keeps the id its model was trained under', function () {
        it('every id in the final result was used for a training', async function () {
            for (var run = 0; run < 8; run++) {
                var trained = new Set();
                var b = build({
                    populationSize: 8,
                    modelTrainingFuction: async p => { trained.add(p._id); return { validationLoss: Math.random() + 0.05, phenotype: p }; }
                });
                var best = await b.api.evolve(3, 0);
                assert.ok(trained.has(best._id), 'best id was never trained: its model would be stored under another id');
                b.inst.population().forEach(o => assert.ok(trained.has(o._id), 'population id never trained: ' + o._id));
            }
        });
    });

    describe('mutation helpers', function () {
        var ga = build().api, N = 20000;
        it('mutateNumber never leaves its limits and starts from a permitted value', function () {
            for (var i = 0; i < N; i++) {
                var v = ga.mutateNumber(5, true, 20, true, 1, 10); assert.ok(v >= 1 && v <= 10 && Number.isInteger(v), 'value ' + v);
                var w = ga.mutateNumber(0, true, 2, false, 1, 10); assert.ok(w >= 1, 'a value of 0 survived outside the range: ' + w);
                var x = ga.mutateNumber(500, true, 50, true, 1, 300); assert.ok(x >= 1 && x <= 300, 'value ' + x);
            }
        });
        it('a step wider than the range still changes the value', function () {
            var same = 0;
            for (var i = 0; i < N; i++) if (ga.mutateNumber(2, true, 200, false, 1, 10) === 2) same++;
            assert.ok(same / N < 0.35, 'unchanged ' + (100 * same / N).toFixed(0) + '%');   // was 83% before the fix
        });
        it('mutateNumberLog stays within limits and moves up and down evenly', function () {
            var up = 0, down = 0, same = 0;
            for (var i = 0; i < N; i++) {
                var v = ga.mutateNumberLog(0.01, 3, 0.00001, 0.1);
                assert.ok(v >= 0.00001 && v <= 0.1 && v >= 0.01 / 3 - 1e-12 && v <= 0.03 + 1e-12, 'value ' + v);
                if (v > 0.01) up++; else if (v < 0.01) down++; else same++;
            }
            assert.ok(Math.abs(up - down) / N < 0.03, `up ${up} down ${down}`);
            assert.ok(same / N > 0.05 && same / N < 0.15, 'unchanged ' + same / N);
        });
        it('mutateNumberLog clamps its start and rejects an unusable range', function () {
            assert.ok(ga.mutateNumberLog(5, 3, 0.00001, 0.1) <= 0.1);
            assert.throws(() => ga.mutateNumberLog(0.01, 3, 0, 0.1));
            assert.throws(() => ga.mutateNumberLog(0.01, 1, 0.00001, 0.1));
        });
        it('mutateOptions only returns listed options, each about equally often', function () {
            var opts = ['a', 'b', 'c', 'd', 'e'], count = {};
            for (var i = 0; i < N; i++) { var o = ga.mutateOptions('a', opts); assert.ok(opts.includes(o)); count[o] = (count[o] || 0) + 1; }
            ['b', 'c', 'd', 'e'].forEach(k => assert.ok(count[k] / N > 0.15 && count[k] / N < 0.25, k + ' ' + count[k] / N));
        });
    });

    describe('4 + 5. parallel execution', function () {
        it('keeps all slots busy, never exceeds the limit, loses no job', async function () {
            var run = 0, peak = 0, started = 0, done = 0, busy = 0, last = Date.now();
            var tick = () => { var t = Date.now(); busy += run * (t - last); last = t; };
            var job = async p => { tick(); run++; started++; peak = Math.max(peak, run); await sleep(10 + Math.random() * 60); tick(); run--; done++; return p; };
            var ga = gaFactory({
                parallelProcessing: true, parallelism: 8,
                mutationFunction: job, crossoverFunction: async (a, b) => [await job(a), b],
                fitnessFunction: () => 1, populationSize: 61, population: [{ t: 1 }]
            });
            var t0 = Date.now(); await ga.evolve(); tick(); var el = Date.now() - t0;
            assert.strictEqual(started, done, 'unfinished jobs');
            assert.ok(peak <= 8, 'peak ' + peak);
            assert.ok(busy / el > 5.5, 'average running only ' + (busy / el).toFixed(2));
        });
        it('cloneCompete honours the limit and finishes promptly', async function () {
            var run = 0, peak = 0;
            var ga = gaFactory({
                parallelProcessing: true, parallelism: 4, population: [{}], fitnessFunction: () => 1,
                mutationFunction: p => p, crossoverFunction: (a, b) => [a, b],
                cloneFunction: async p => { run++; peak = Math.max(peak, run); await sleep(100); run--; return Object.assign({}, p); }
            });
            var t0 = Date.now(); await ga.cloneCompete({ a: 1 }, 40);
            var el = Date.now() - t0;
            assert.ok(peak <= 4 && peak >= 3, 'peak ' + peak);
            assert.ok(el < 1500, 'took ' + el + ' ms');
        });
    });

    describe('7. failing evaluations', function () {
        it('a throwing evaluation becomes a failed candidate, not an exception', async function () {
            var cfg = build({ modelTrainingFuction: async () => { throw Error('boom'); } }).cfg;
            var r = await cfg.mutationFunction({ x: 1 });
            assert.ok(isNaN(r.validationLoss));
            var [c] = await cfg.crossoverFunction({ x: 1 }, { x: 2 });
            assert.ok(isNaN(c.validationLoss));
        });
        it('a run with ~30% random failures still completes', async function () {
            var w = build({
                modelTrainingFuction: async p => { if (Math.random() < 0.3) throw Error('x'); return { validationLoss: Math.random() + 0.1 }; },
                populationSize: 8, parallelProcessing: true, parallelism: 3
            }).api;
            var best = await w.evolve(3, 0);
            assert.ok(isFinite(best.validationLoss));
        });
    });

    describe('8. checkpoint / resume', function () {
        it('resumes from the saved generation and never gets worse', async function () {
            var file = path.join(os.tmpdir(), 'ga-ckpt-' + process.pid + '.json');
            try { fs.unlinkSync(file); } catch (e) { }
            var evals = 0;
            var mk = () => build({
                checkpointFile: file, populationSize: 6,
                modelTrainingFuction: async p => { evals++; return { validationLoss: Math.random() + 0.05, phenotype: p }; }
            }).api;
            var first = await mk().evolve(3, 0);
            assert.ok(fs.existsSync(file));
            assert.ok(!fs.existsSync(file + '.tmp'), 'temporary file left behind');
            assert.strictEqual(JSON.parse(fs.readFileSync(file)).generation, 3);
            var before = evals;
            var second = await mk().evolve(3, 0);   // already done: nothing to run
            assert.strictEqual(evals, before);
            assert.ok(second.validationLoss <= first.validationLoss);
            await mk().evolve(6, 0);
            assert.strictEqual(JSON.parse(fs.readFileSync(file)).generation, 6);
            fs.unlinkSync(file);
        });
    });

    describe('9. TensorFlow is optional', function () {
        it('the library loads and runs without @tensorflow/tfjs-node', async function () {
            var realLoad = Module._load;
            Module._load = function (r, ...a) {
                if (r === '@tensorflow/tfjs-node') throw Error('Cannot find module ' + r);
                return realLoad.call(this, r, ...a);
            };
            try {
                var w = build({ populationSize: 4 }).api;
                var best = await w.evolve(1, 0);
                assert.ok(best);
            } finally { Module._load = realLoad; }
        });
    });

    describe('limitCopies option', function () {
        async function trainings(limit) {
            var n = 0;
            var w = build({
                limitCopies: limit, populationSize: 20,
                modelTrainingFuction: async p => { n++; return { validationLoss: Math.random() + 0.05, phenotype: p }; }
            }).api;
            var best = await w.evolve(6, 0);
            assert.ok(isFinite(best.validationLoss));
            return n;
        }
        it('trains more new designs than the default, and both complete', async function () {
            var on = 0, off = 0;
            for (var r = 0; r < 5; r++) { on += await trainings(true); off += await trainings(false); }
            assert.ok(on > off, `limitCopies ${on} vs default ${off} trainings`);
        });
    });
});

describe('6. Node worker_threads starter', function () {
    var Starter = require('../distributed-training/workers/worker_starter.js');
    var dir = fs.mkdtempSync(path.join(os.tmpdir(), 'ga-w-'));
    var ok = path.join(dir, 'ok.js'), dieOnce = path.join(dir, 'dieOnce.js'), dieAlways = path.join(dir, 'dieAlways.js'), flag = path.join(dir, 'flag').replace(/\\/g, '/');
    before(function () {
        fs.writeFileSync(ok, "require('worker_threads').parentPort.postMessage({ok:true})");
        fs.writeFileSync(dieOnce, `const fs=require('fs');if(!fs.existsSync('${flag}')){fs.writeFileSync('${flag}','1');process.exit(1)}require('worker_threads').parentPort.postMessage({ok:true,retried:true})`);
        fs.writeFileSync(dieAlways, "process.exit(1)");
    });
    after(function () { fs.rmSync(dir, { recursive: true, force: true }); });

    it('returns the worker result', async function () {
        assert.deepStrictEqual(await new Starter(ok).trainModel({}, {}, 0.2), { ok: true });
    });
    it('retries once when the worker dies', async function () {
        var r = await new Starter(dieOnce).trainModel({}, {}, 0.2);
        assert.strictEqual(r.retried, true);
    });
    it('gives a clear error after 3 attempts', async function () {
        await assert.rejects(new Starter(dieAlways).trainModel({}, {}, 0.2), /exited early/);
    });
});
