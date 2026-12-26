// End-to-end tests against a real RabbitMQ in Docker and real workers.
//   MODE=python-local   Python worker as a local process
//   MODE=python-docker  Python worker in the tfjs-ks-python-worker image (the image Kubernetes uses)
//   MODE=node-docker    JavaScript worker in the tfjs-ks-worker image   (the "non python" mode)
// Run:  MODE=python-local npx mocha --timeout 600000 test/integration/integration.js
const assert = require('assert');
const path = require('path');
const fs = require('fs');
const os = require('os');
const { spawn, spawnSync } = require('child_process');
const tf = require('@tensorflow/tfjs-node');

const MODE = process.env.MODE || 'python-local';
const PYTHON = MODE.startsWith('python');
const DOCKER = MODE.endsWith('docker');
const ROOT = path.resolve(__dirname, '../..');
const PYDIR = path.join(ROOT, 'distributed-training/kubernetes/docker/python_worker');
const NODEDIR = path.join(ROOT, 'distributed-training/kubernetes/docker/worker');
const IMAGE = PYTHON ? 'tfjs-ks-python-worker' : 'tfjs-ks-worker';
const RABBIT = 'ga-rabbit', NET = 'ga-net', MGMT = 'http://localhost:31672';
const DATA_PORT = 3000;
const dataHost = DOCKER ? 'host.docker.internal' : '127.0.0.1';

process.env.RABBITMQ_HOST = '127.0.0.1';
const Starter = require('../../distributed-training/kubernetes/worker_local_starter');
const TFJS = require('../../index');
const DataServer = require('./data-server');
const utils = require('../../utils');
const sleep = ms => new Promise(r => setTimeout(r, ms));
const sh = (cmd, args, opts) => spawnSync(cmd, args, Object.assign({ encoding: 'utf8' }, opts));
const docker = (...a) => sh('docker', a);

async function api(p) {
    const r = await fetch(MGMT + p, { headers: { Authorization: 'Basic ' + Buffer.from('guest:guest').toString('base64') } });
    return r.json();
}
const queues = async () => (await api('/api/queues')).map(q => ({ name: q.name, messages: q.messages, args: q.arguments, consumers: q.consumers, unacked: q.messages_unacknowledged }));

// ---- workers ----------------------------------------------------------------------------------
var workers = [], wcount = 0, respawn = false, tmpCwd;

function startWorker() {
    const name = `ga-worker-${++wcount}`;
    var w = { name, dead: false };
    if (DOCKER) {
        docker('rm', '-f', name);
        const r = docker('run', '-d', '--name', name, '--network', NET, '--add-host', 'host.docker.internal:host-gateway',
            '-e', 'JOB_NAME=tfjsjob', '-e', 'RABBITMQ_HOST=rabbitmq-service', '-e', 'RABBITMQ_PORT=5672', IMAGE);
        assert.strictEqual(r.status, 0, r.stderr);
        w.kill = () => docker('kill', name);
        w.logs = () => { const l = docker('logs', name); return l.stdout + l.stderr; };
        w.alive = () => docker('inspect', '-f', '{{.State.Running}}', name).stdout.trim() === 'true';
    } else {
        var log = '';
        const p = spawn('python', ['-u', path.join(PYDIR, 'worker-start.py')], {
            cwd: tmpCwd, env: Object.assign({}, process.env, { JOB_NAME: 'tfjsjob', RABBITMQ_HOST: '127.0.0.1', RABBITMQ_PORT: '30000', TF_CPP_MIN_LOG_LEVEL: '3' })
        });
        p.stdout.on('data', d => log += d); p.stderr.on('data', d => log += d);
        w.kill = () => spawnSync('taskkill', ['/PID', String(p.pid), '/T', '/F']);
        w.logs = () => log;
        w.alive = () => p.exitCode === null;
    }
    workers.push(w);
    return w;
}
// all at once: with sequential kills the job moves to the next worker, which then dies as well, and counts as another attempt
const killAll = () => { if (DOCKER) docker('kill', ...workers.map(w => w.name)); else workers.forEach(w => w.kill()); };
const stopWorkers = () => { workers.forEach(w => { try { w.kill(); } catch (e) { } if (DOCKER) docker('rm', '-f', w.name); }); workers = []; };
// restarts workers that die, like a Kubernetes Job with several pods would
setInterval(() => { if (respawn) workers.filter(w => !w.dead && !w.alive()).forEach(w => { w.dead = true; startWorker(); }); }, 1000).unref();
const waitWorkerReady = async (w, ms = 180000) => {
    const t0 = Date.now();
    while (Date.now() - t0 < ms) {
        // the management api can refuse connections for a moment while the broker is still starting
        const qs = await queues().catch(() => []);
        if (qs.find(q => q.name === 'tfjsjob-INPUT' && q.consumers > 0)) return;
        if (!w.alive()) throw Error('worker died:\n' + w.logs());
        await sleep(1000);
    }
    throw Error('worker not ready:\n' + w.logs());
};
const consumers = async () => ((await queues()).find(q => q.name === 'tfjsjob-INPUT') || { consumers: 0 }).consumers;

// ---- jobs -------------------------------------------------------------------------------------
var dataServer, starter;
const sources = () => new (require('../../data-service').DataSetSources)(
    { host: dataHost, path: '/syn-training', port: String(DATA_PORT), cache_id: 'syn-training', cache_batch_size: DataServer.CACHE_BATCH },
    { host: dataHost, path: '/syn-validation', port: String(DATA_PORT), cache_id: 'syn-validation', cache_batch_size: DataServer.CACHE_BATCH });

async function buildModelJson(good) {
    if (PYTHON) return { buildModel: good ? fs.readFileSync(path.join(__dirname, 'buildModel.py')).toString() : 'def buildModel(w, s):\n    raise RuntimeError("model does not build")\n' };
    if (!good) return '{}';
    const m = tf.sequential({ layers: [tf.layers.dense({ units: 8, activation: 'relu', inputShape: [2] }), tf.layers.dense({ units: 1 })] });
    const r = await m.save(tf.io.withSaveHandler(async a => a));
    r.weightData = Buffer.from(r.weightData).toString('base64');
    return JSON.stringify(r);
}
function phenotype(o) {
    return Object.assign({ _id: utils.guidGenerator(), epochs: 5, batchSize: 16, learningRate: 0.01, hiddenLayerUnits: 8, optimizer: 'adam', loss: 'meanSquaredError' }, o);
}
async function train(o, good = true, abort = 50, timeLimit = 0, worker = starter) {
    const p = phenotype(o);
    return worker.trainModel(p, await buildModelJson(good), sources(), 0.2, abort, timeLimit);
}

// ---- tests ------------------------------------------------------------------------------------
describe(`Integration (${MODE})`, function () {
    this.timeout(600000);
    var origCwd = process.cwd();

    before(async function () {
        tmpCwd = fs.mkdtempSync(path.join(os.tmpdir(), 'ga-int-'));
        if (DOCKER) {
            if (docker('image', 'inspect', IMAGE).status !== 0) {
                const r = sh('docker', ['build', '-t', IMAGE, PYTHON ? PYDIR : NODEDIR], { stdio: 'inherit' });
                assert.strictEqual(r.status, 0, 'image build failed');
            }
        }
        docker('rm', '-f', RABBIT); docker('network', 'create', NET);
        // the same consumer_timeout as distributed-training/kubernetes/rabbitmq/rabbitmq-statefulset.yaml
        const conf = path.join(tmpCwd, '90-consumer-timeout.conf'); fs.writeFileSync(conf, 'consumer_timeout = 604800000\n');
        var r = docker('create', '--name', RABBIT, '--network', NET, '--network-alias', 'rabbitmq-service',
            '-p', '30000:5672', '-p', '31672:15672', 'rabbitmq:3.12.1-management');
        assert.strictEqual(r.status, 0, r.stderr);
        assert.strictEqual(docker('cp', conf, RABBIT + ':/etc/rabbitmq/conf.d/90-consumer-timeout.conf').status, 0);
        r = docker('start', RABBIT);
        assert.strictEqual(r.status, 0, r.stderr);
        for (var i = 0; i < 90; i++) { try { await queues(); break; } catch (e) { await sleep(1000); } }
        dataServer = await DataServer.start(DATA_PORT);
        starter = new Starter('job', 2, 120, PYTHON ? 'python' : undefined);
        process.chdir(tmpCwd);          // model files go to a temporary folder, not into the repository
        respawn = false;
        const a = startWorker(), b = startWorker();
        await waitWorkerReady(a);
        while ((await consumers()) < 2) await sleep(1000);
    });

    after(function () {
        // connections that are still open when the broker is removed report "Unexpected close"; not a test failure
        process.removeAllListeners('uncaughtException');
        process.on('uncaughtException', e => { if (!/Unexpected close|Heartbeat timeout|ECONNRESET/.test(String(e))) console.error(e); });
        process.chdir(origCwd); respawn = false;
        stopWorkers(); docker('rm', '-f', RABBIT); docker('network', 'rm', NET);
        if (dataServer) dataServer.close();
        try { fs.rmSync(tmpCwd, { recursive: true, force: true }); } catch (e) { }
    });

    it('the broker allows jobs to be held for 7 days before they are requeued', function () {
        const r = docker('exec', RABBIT, 'rabbitmqctl', 'eval', 'application:get_env(rabbit, consumer_timeout).');
        assert.ok(r.stdout.includes('604800000'), r.stdout + r.stderr);
    });

    it('trains a model and returns a finite loss', async function () {
        const r = await train({ epochs: 8 });
        assert.ok(isFinite(r.validationLoss), 'loss ' + r.validationLoss);
        assert.ok(r.validationLoss < 3, 'loss ' + r.validationLoss);
        const modelFile = path.join(tmpCwd, '_runtime/models', r.phenotype._id, PYTHON ? 'model.keras' : 'model.json');
        assert.ok(fs.existsSync(modelFile), 'model not stored: ' + modelFile);
    });

    it('trains for the number of epochs that was asked', async function () {
        const r = await train({ epochs: 6 }, true, 1000);
        assert.strictEqual(r.phenotype.epochs, 6);
    });

    it('reports a model that cannot be built as failed, quickly, and keeps working', async function () {
        const t0 = Date.now();
        const bad = await train({}, false);
        assert.ok(isNaN(bad.validationLoss));
        assert.ok(Date.now() - t0 < 60000, 'took ' + (Date.now() - t0) + ' ms');
        const good = await train({ epochs: 3 });
        assert.ok(isFinite(good.validationLoss));
    });

    it('runs 6 jobs at once on 2 workers; each gets its own answer', async function () {
        const ids = Array.from({ length: 6 }, () => utils.guidGenerator());
        const res = await Promise.all(ids.map(id => train({ _id: id, epochs: 4 })));
        res.forEach((r, i) => { assert.ok(isFinite(r.validationLoss), 'job ' + i); assert.strictEqual(r.phenotype._id, ids[i]); });
    });

    it('leaves no answer queues behind', async function () {
        await sleep(1000);
        const left = (await queues()).filter(q => q.name.startsWith('tfjsjob-OUTPUT-') && !q.name.endsWith('-heartbeat'));
        assert.deepStrictEqual(left.map(q => q.name), []);
    });

    it('downloads each data set once per worker folder (cache works)', function () {
        assert.ok(dataServer.requests() <= 2 * 2 * 3 * 2, 'requests ' + dataServer.requests());
    });

    if (PYTHON) {
        it('keeps only the latest progress message, and the queue expires', async function () {
            const hb = (await queues()).filter(q => q.name.endsWith('-heartbeat'));
            assert.ok(hb.length > 0);
            hb.forEach(q => { assert.ok(q.messages <= 1, q.name + ' holds ' + q.messages); assert.strictEqual(q.args['x-expires'], 3600000); assert.strictEqual(q.args['x-max-length'], 1); });
        });
    }

    // a job that runs for roughly 40 s: the Python worker stops at its time limit, the JavaScript worker runs the epochs
    const longJob = id => PYTHON ? train({ _id: id, epochs: 100000 }, true, 1000000, 40) : train({ _id: id, epochs: 600 }, true, 1000000, 0);
    const jobRunning = async () => { for (var i = 0; i < 240; i++) { const q = (await queues()).find(q => q.name === 'tfjsjob-INPUT'); if (q && q.unacked >= 1) return; await sleep(500); } throw Error('job never started. queues: ' + JSON.stringify(await queues()) + '\n' + workers.map(w => w.name + ' alive=' + w.alive() + '\n' + w.logs().slice(-800)).join('\n')); };

    it('a job is redone by another worker when its worker dies', async function () {
        const id = utils.guidGenerator();
        const job = longJob(id);
        await jobRunning(); await sleep(5000);
        killAll();                                                            // every worker dies mid-job
        await sleep(2000);
        stopWorkers();
        const a = startWorker(), b = startWorker();
        const r = await job;
        assert.ok(isFinite(r.validationLoss), 'job lost: ' + r.validationLoss);
        assert.strictEqual(r.phenotype._id, id);
        await waitWorkerReady(a);
    });

    it('a job that kills every worker is given up after 3 attempts, and others still finish', async function () {
        if (PYTHON) {
            respawn = true;
            const poison = { buildModel: 'import os\ndef buildModel(w, s):\n    os._exit(1)\n' };
            const r = await starter.trainModel(phenotype({}), poison, sources(), 0.2, 50, 0);
            assert.ok(isNaN(r.validationLoss));
            respawn = false;
        } else {
            const job = longJob(utils.guidGenerator());
            for (var attempt = 1; attempt <= 3; attempt++) {
                await jobRunning(); await sleep(3000);
                killAll(); await sleep(1000);
                stopWorkers(); startWorker(); startWorker();
            }
            const r = await job;
            assert.ok(isNaN(r.validationLoss), 'loss ' + r.validationLoss);
        }
        for (var i = 0; i < 180 && (await consumers()) < 1; i++) { if (!workers.some(w => w.alive())) startWorker(); await sleep(1000); }
        const ok = await train({ epochs: 3 });
        assert.ok(isFinite(ok.validationLoss));
    });

    it('a complete GA run over the workers finishes with a working model', async function () {
        respawn = false;
        while ((await consumers()) < 2) { if (workers.filter(w => w.alive()).length < 2) startWorker(); await sleep(1000); }
        const modelJson = await buildModelJson(true);
        var ga = TFJS({
            parallelProcessing: true, parallelism: 2, populationSize: 6, validationSplit: 0.2, modelAbortThreshold: 50, modelTrainingTimeThreshold: 0,
            tensors: sources(),
            modelBuilderFunction: () => ({}),
            parameterMutationFunction: old => !old ? phenotype({ epochs: 6 }) : Object.assign({}, old, {
                epochs: Math.max(3, old.epochs + Math.round(Math.random() * 4 - 2)), hiddenLayerUnits: 4 + Math.floor(Math.random() * 12), learningRate: 0.005 + Math.random() * 0.03 }),
            modelTrainingFuction: async function (p) {
                const r = await starter.trainModel(p, modelJson, this.tensors, this.validationSplit, this.modelAbortThreshold, this.modelTrainingTimeThreshold);
                return { validationLoss: parseFloat(r.validationLoss) };
            }
        });
        const best = await ga.evolve(2, 0);
        assert.ok(isFinite(best.validationLoss) && best.validationLoss < 3, 'best ' + best.validationLoss);
    });
});
