// Synthetic regression data (y = 2*x0 - x1 + noise) served the way examples/example-data-service.js does.

function makeRows(n, seed) {
    var s = seed;
    const rnd = () => { s = (s * 1664525 + 1013904223) % 4294967296; return s / 4294967296; };
    var xs = [], ys = [];
    for (var i = 0; i < n; i++) {
        var a = rnd() * 2 - 1, b = rnd() * 2 - 1;
        xs.push([a, b]); ys.push([2 * a - b + (rnd() - 0.5) * 0.1]);
    }
    return { xs, ys };
}

const TRAIN_ROWS = 640, VAL_ROWS = 128, CACHE_BATCH = 64;

function start(port) {
    const http = require('http'), data = { training: makeRows(TRAIN_ROWS, 1), validation: makeRows(VAL_ROWS, 2) };
    var requests = 0;
    const server = http.createServer((req, res) => {
        const u = new URL(req.url, 'http://x'), m = /^\/syn-(training|validation)$/.exec(u.pathname);
        if (!m) { res.writeHead(404); return res.end(); }
        requests++;
        const size = parseInt(u.searchParams.get('cache_batch_size')), idx = parseInt(u.searchParams.get('index'));
        const d = data[m[1]], from = idx * size;
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({
            value: JSON.stringify({ xs: d.xs.slice(from, from + size), ys: d.ys.slice(from, from + size) }),
            done: from + size >= d.xs.length
        }));
    });
    return new Promise(resolve => server.listen(port, '0.0.0.0', () => resolve({ close: () => server.close(), requests: () => requests })));
}

module.exports = { start, TRAIN_ROWS, VAL_ROWS, CACHE_BATCH };

// stand-alone: node data-server.js <port>   (used to run the data service inside Docker for the minikube tests)
if (require.main === module) start(parseInt(process.argv[2] || '3000')).then(() => console.log('data server ready'));
