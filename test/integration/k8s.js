// End-to-end tests on a local minikube cluster: RabbitMQ and the workers run as Kubernetes pods, created by worker_starter.js.
//   MODE=python  Python worker image (tfjs-ks-python-worker)
//   MODE=node    JavaScript worker image (tfjs-ks-worker)
// Needs minikube running and the images built. Run: MODE=python npx mocha --timeout 900000 test/integration/k8s.js
const assert = require('assert');
const path = require('path');
const { spawn, spawnSync } = require('child_process');
const tf = require('@tensorflow/tfjs-node');
const fs = require('fs');

const MODE = process.env.MODE || 'python';
const PYTHON = MODE === 'python';
const ROOT = path.resolve(__dirname, '../..');
const K8S = path.join(ROOT, 'distributed-training/kubernetes');
process.env.RABBITMQ_HOST = '127.0.0.1';

const WorkerStarter = require('../../distributed-training/kubernetes/worker_starter');
const TFJS = require('../../index');
const DataServer = require('./data-server');   // CACHE_BATCH; the server itself runs in a container
const DataService = require('../../data-service');
const utils = require('../../utils');
const sleep = ms => new Promise(r => setTimeout(r, ms));
const kubectl = (...a) => spawnSync('kubectl', a, { encoding: 'utf8' });
const pods = job => JSON.parse(kubectl('get', 'pods', '-l', `job-name=${job}`, '-o', 'json').stdout || '{"items":[]}').items;
const running = job => pods(job).filter(p => p.status.phase === 'Running');
const unacked = () => {
    const r = kubectl('exec', 'rabbitmq-0', '--', 'rabbitmqctl', '-q', 'list_queues', 'name', 'messages_unacknowledged', 'consumers');
    return r.stdout.split('\n').map(l => l.trim().split(/\s+/)).filter(c => c.length === 3).map(c => ({ name: c[0], unacked: +c[1], consumers: +c[2] }));
};

var dataHost, forward, worker, jobName;
const sources = () => new DataService.DataSetSources(
    { host: dataHost, path: '/syn-training', port: '3000', cache_id: 'syn-training', cache_batch_size: DataServer.CACHE_BATCH },
    { host: dataHost, path: '/syn-validation', port: '3000', cache_id: 'syn-validation', cache_batch_size: DataServer.CACHE_BATCH });

async function modelJson() {
    if (PYTHON) return { buildModel: fs.readFileSync(path.join(__dirname, 'buildModel.py')).toString() };
    const m = tf.sequential({ layers: [tf.layers.dense({ units: 8, activation: 'relu', inputShape: [2] }), tf.layers.dense({ units: 1 })] });
    const r = await m.save(tf.io.withSaveHandler(async a => a));
    r.weightData = Buffer.from(r.weightData).toString('base64');
    return JSON.stringify(r);
}
const phenotype = o => Object.assign({ _id: utils.guidGenerator(), epochs: 5, batchSize: 16, learningRate: 0.01, hiddenLayerUnits: 8, optimizer: 'adam', loss: 'meanSquaredError' }, o);
const train = async (o, abort = 50, limit = 0) => worker.trainModel(phenotype(o), await modelJson(), sources(), 0.2, abort, limit);

describe(`Kubernetes (minikube, ${MODE} worker)`, function () {
    this.timeout(900000);
    var cwd = process.cwd();

    before(async function () {
        assert.strictEqual(spawnSync('minikube', ['status', '-f', '{{.Host}}'], { encoding: 'utf8' }).stdout.trim(), 'Running', 'minikube is not running');
        const image = PYTHON ? 'tfjs-ks-python-worker' : 'tfjs-ks-worker';
        assert.strictEqual(spawnSync('docker', ['image', 'inspect', image]).status, 0, image + ' image is not built');
        // `minikube image load <name>` needs wmic, which newer Windows versions no longer have: load from a tar file instead
        if (!spawnSync('minikube', ['image', 'ls'], { encoding: 'utf8' }).stdout.includes(image + ':latest')) {
            const tar = path.join(require('os').tmpdir(), image + '.tar');
            assert.strictEqual(spawnSync('docker', ['save', image + ':latest', '-o', tar]).status, 0);
            assert.strictEqual(spawnSync('minikube', ['image', 'load', tar], { encoding: 'utf8' }).status, 0, 'image load failed');
            fs.unlinkSync(tar);
        }
        for (const f of ['rabbitmq/rabbitmq-service.yaml', 'rabbitmq/rabbitmq-statefulset.yaml', 'pv-volume.yml', 'pv-claim.yml'])
            assert.strictEqual(kubectl('apply', '-f', path.join(K8S, f)).status, 0, f);
        for (var i = 0; i < 120 && kubectl('get', 'pod', 'rabbitmq-0', '-o', 'jsonpath={.status.phase}').stdout !== 'Running'; i++) await sleep(2000);
        for (i = 0; i < 60 && kubectl('exec', 'rabbitmq-0', '--', 'rabbitmq-diagnostics', '-q', 'ping').status !== 0; i++) await sleep(2000);
        forward = spawn('kubectl', ['port-forward', 'service/rabbitmq-service', '30000:5672']);
        await sleep(3000);
        // neither host.minikube.internal nor host.docker.internal resolves inside the minikube node on every setup, so the data
        // service runs as a container on the minikube docker network and the pods reach it by its address
        spawnSync('docker', ['rm', '-f', 'ga-data']);
        assert.strictEqual(spawnSync('docker', ['run', '-d', '--name', 'ga-data', '--network', 'minikube', '-v', __dirname + ':/srv:ro', 'node:22', 'node', '/srv/data-server.js', '3000'], { encoding: 'utf8' }).status, 0, 'data server container');
        dataHost = spawnSync('docker', ['inspect', '-f', '{{(index .NetworkSettings.Networks "minikube").IPAddress}}', 'ga-data'], { encoding: 'utf8' }).stdout.trim();
        assert.ok(dataHost, 'no data server address');
        await sleep(2000);
        process.chdir(require('fs').mkdtempSync(path.join(require('os').tmpdir(), 'ga-k8s-')));
        jobName = `job-tfjs-node-${utils.guidGenerator()}`;
        worker = new WorkerStarter(jobName, 2, 600, PYTHON ? 'python' : undefined, {});
        // the job queue name is derived from the job name: the python/node workers read JOB_NAME from the Job
        await worker.startJob();
        for (i = 0; i < 180 && running(jobName).length < 2; i++) await sleep(2000);
        assert.strictEqual(running(jobName).length, 2, 'pods did not start:\n' + kubectl('describe', 'pods', '-l', `job-name=${jobName}`).stdout.slice(-1500));
    });

    afterEach(function () {
        if (this.currentTest.state === 'failed') console.error(`--- worker pod logs\n${kubectl('logs', '-l', `job-name=${jobName}`, '--tail=25', '--prefix').stdout}`);
    });

    after(async function () {
        process.chdir(cwd);
        process.removeAllListeners('uncaughtException');
        process.on('uncaughtException', e => { if (!/Unexpected close|Heartbeat timeout|ECONNRESET/.test(String(e))) console.error(e); });
        try { await worker.stopJob(); } catch (e) { }
        if (forward) forward.kill();
        spawnSync('docker', ['rm', '-f', 'ga-data']);
    });

    it('the Job creates the requested number of pods', function () {
        assert.strictEqual(pods(jobName).length, 2);
    });

    it('the RabbitMQ pod allows jobs to be held for 7 days before they are requeued', function () {
        const r = kubectl('exec', 'rabbitmq-0', '--', 'rabbitmqctl', 'eval', 'application:get_env(rabbit, consumer_timeout).');
        assert.ok(r.stdout.includes('604800000'), r.stdout + r.stderr);
    });

    it('trains a model in a pod and returns a finite loss', async function () {
        const r = await train({ epochs: 8 });
        assert.ok(isFinite(r.validationLoss) && r.validationLoss < 3, 'loss ' + r.validationLoss);
    });

    it('runs 6 jobs at once on 2 pods; each gets its own answer', async function () {
        const ids = Array.from({ length: 6 }, () => utils.guidGenerator());
        const res = await Promise.all(ids.map(id => train({ _id: id, epochs: 4 })));
        res.forEach((r, i) => { assert.ok(isFinite(r.validationLoss)); assert.strictEqual(r.phenotype._id, ids[i]); });
    });

    it('reports a model that cannot be built as failed, and keeps working', async function () {
        const bad = await worker.trainModel(phenotype({}), PYTHON ? { buildModel: 'def buildModel(w, s):\n    raise RuntimeError("no")\n' } : '{}', sources(), 0.2, 50, 0);
        assert.ok(isNaN(bad.validationLoss));
        assert.ok(isFinite((await train({ epochs: 3 })).validationLoss));
    });

    it('a job is redone by a new pod when its pod is deleted', async function () {
        const id = utils.guidGenerator();
        const p = phenotype({ _id: id, epochs: PYTHON ? 100000 : 600 });
        const job = worker.trainModel(p, await modelJson(), sources(), 0.2, 1000000, PYTHON ? 60 : 0);
        for (var i = 0; i < 240 && !unacked().some(q => q.name === `${jobName}-INPUT` && q.unacked >= 1); i++) await sleep(1000);
        await sleep(5000);
        // delete every running pod: the Job controller starts replacements, and RabbitMQ hands the unanswered job to one of them
        running(jobName).forEach(p => kubectl('delete', 'pod', p.metadata.name, '--grace-period=0', '--force'));
        const r = await job;
        assert.ok(isFinite(r.validationLoss), 'job lost: ' + r.validationLoss);
        assert.strictEqual(r.phenotype._id, id);
    });

    it('a complete GA run over the pods finishes with a working model', async function () {
        const mj = await modelJson();
        const ga = TFJS({
            parallelProcessing: true, parallelism: 2, populationSize: 6, validationSplit: 0.2, modelAbortThreshold: 50, modelTrainingTimeThreshold: 0,
            tensors: sources(), modelBuilderFunction: () => ({}),
            parameterMutationFunction: old => !old ? phenotype({ epochs: 6 }) : Object.assign({}, old, { epochs: Math.max(3, old.epochs + Math.round(Math.random() * 4 - 2)), hiddenLayerUnits: 4 + Math.floor(Math.random() * 12) }),
            modelTrainingFuction: async function (p) {
                const r = await worker.trainModel(p, mj, this.tensors, this.validationSplit, this.modelAbortThreshold, this.modelTrainingTimeThreshold);
                return { validationLoss: parseFloat(r.validationLoss) };
            }
        });
        const best = await ga.evolve(2, 0);
        assert.ok(isFinite(best.validationLoss) && best.validationLoss < 3, 'best ' + best.validationLoss);
    });

    it('stopJob removes the Job and its pods', async function () {
        await worker.stopJob();
        for (var i = 0; i < 60 && pods(jobName).length; i++) await sleep(2000);
        assert.strictEqual(pods(jobName).length, 0);
    });
});
