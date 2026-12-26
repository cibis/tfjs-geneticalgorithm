"""Unit tests for worker.py (no RabbitMQ needed). Run from this folder:  python -m unittest test_worker -v"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import worker  # noqa: E402


def make_cache(root, cache_id, rows, block):
    """Writes rows 0..rows-1 (x = [i], y = [i]) in blocks of `block`, like the Node data service does."""
    d = os.path.join(root, cache_id)
    os.makedirs(d)
    for b, start in enumerate(range(0, rows, block)):
        idx = list(range(start, min(start + block, rows)))
        item = {"xs": [[i] for i in idx], "ys": [[i] for i in idx]}
        if b == 0:
            item["itemsCnt"] = rows
        with open(os.path.join(d, f"{b}.json"), "w") as f:
            json.dump(item, f)


def load(root, cache_id, options, rows=100, block=30):
    make_cache(root, cache_id, rows, block)
    worker.CACHE_STORAGE = root + "/"
    ds = worker.DataSet("h", "/p", 1, cache_id, block, options)
    ds.download()
    return ds


def rows_of(ds):
    out = []
    for xs, _ in ds:
        out.extend(int(x[0]) for x in xs)
    return out


class DataSetTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.old = worker.CACHE_STORAGE

    def tearDown(self):
        worker.CACHE_STORAGE = self.old
        shutil.rmtree(self.root, ignore_errors=True)

    def test_training_part_has_no_repeated_or_skipped_rows(self):
        ds = load(self.root, "a", {"batch_size": 8, "first": 80})
        rows = rows_of(ds)
        self.assertEqual(rows, list(range(80)))          # 10 batches, contiguous across blocks

    def test_last_batch_is_delivered(self):
        ds = load(self.root, "b", {"batch_size": 8})
        self.assertEqual(len(rows_of(ds)) // 8, 12)       # 100 rows -> 12 full batches

    def test_early_stopping_part_does_not_overlap_training(self):
        train = set(rows_of(load(self.root, "c", {"batch_size": 8, "first": 80})))
        shutil.rmtree(self.root + "/c")
        held = rows_of(load(self.root, "c2", {"batch_size": 8, "last": 20}))
        self.assertTrue(held)
        self.assertEqual(train & set(held), set())
        self.assertGreaterEqual(min(held), 80)

    def test_iterating_twice_gives_the_same_rows(self):
        ds = load(self.root, "d", {"batch_size": 8, "first": 80})
        self.assertEqual(rows_of(ds), rows_of(ds))

    def test_part_too_small_for_one_batch_fails_clearly(self):
        with self.assertRaisesRegex(Exception, "not enough rows"):
            load(self.root, "e", {"batch_size": 8, "last": 5}, rows=20, block=10)

    def test_cache_batch_must_exceed_batch_size(self):
        with self.assertRaises(Exception):
            worker.DataSet("h", "/p", 1, "x", 8, {"batch_size": 8})


class EarlyStopTests(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(worker, "signalHeartbeat"); p.start(); self.addCleanup(p.stop)
        e = mock.patch.dict(os.environ, {"JOB_NAME": "unit"}); e.start(); self.addCleanup(e.stop)

    def cb(self, limit):
        c = worker.CustomEarlyStopCallback(limit, None, {"epochs": 5, "_id": "x"}, "g")
        c.set_model(mock.Mock(stop_training=False))
        c.on_epoch_begin(0)
        return c

    def test_zero_means_no_time_limit(self):
        for limit in (0, None):
            c = self.cb(limit)
            c.on_epoch_end(0, {"loss": 1})
            self.assertFalse(c.model.stop_training, limit)

    def test_real_limit_still_stops(self):
        c = self.cb(1)
        c.training_start_time = c.training_start_time.replace(year=2000)
        c.on_epoch_end(0, {"loss": 1})
        self.assertTrue(c.model.stop_training)


class FakeChannel:
    def __init__(self):
        self.acks, self.published = [], []

    def basic_ack(self, delivery_tag):
        self.acks.append(delivery_tag)

    def basic_publish(self, **kw):
        self.published.append(kw)


def msg(phenotype_id="p1"):
    return json.dumps({"workerData": {"phenotype": {"_id": phenotype_id, "epochs": 3}}}).encode()


class HandleMessageTests(unittest.TestCase):
    def setUp(self):
        worker.inputQueue = "JOB-INPUT"
        self.replies = []
        self.patch = mock.patch.object(worker, "writeQueue", lambda i, r: self.replies.append((i, r)))
        self.patch.start()

    def tearDown(self):
        self.patch.stop()

    def run_msg(self, body, redelivered=False, headers=None, process=None):
        ch = FakeChannel()
        method = mock.Mock(delivery_tag=7, redelivered=redelivered)
        props = mock.Mock(headers=headers)
        with mock.patch.object(worker, "processJob", process or mock.Mock(side_effect=RuntimeError("model does not build"))):
            worker.handleMessage(ch, method, props, body)
        return ch

    def test_build_failure_is_reported_and_acked(self):
        ch = self.run_msg(msg())
        self.assertEqual(ch.acks, [7])
        self.assertEqual(len(self.replies), 1)
        i, r = self.replies[0]
        self.assertEqual(i, "p1")
        self.assertIsNone(r["validationLoss"])
        self.assertIn("does not build", r["error"])
        self.assertNotIn("modelJson", r)

    def test_nan_loss_is_reported_as_failure(self):
        ch = self.run_msg(msg(), process=mock.Mock(return_value={"validationLoss": float("nan")}))
        self.assertIsNone(self.replies[0][1]["validationLoss"])

    def test_success_is_answered_then_acked(self):
        ok = {"validationLoss": 0.5, "modelJson": "00"}
        ch = self.run_msg(msg(), process=mock.Mock(return_value=ok))
        self.assertEqual(self.replies, [("p1", ok)])
        self.assertEqual(ch.acks, [7])

    def test_unreadable_message_is_dropped(self):
        ch = self.run_msg(b"not json")
        self.assertEqual(ch.acks, [7])
        self.assertEqual(self.replies, [])

    def test_redelivered_job_is_republished_with_counter(self):
        process = mock.Mock()
        ch = self.run_msg(msg(), redelivered=True, process=process)
        process.assert_not_called()                       # not retrained in this call
        self.assertEqual(len(ch.published), 1)
        self.assertEqual(ch.published[0]["properties"].headers, {"x-attempt": 2})
        self.assertEqual(ch.acks, [7])
        self.assertEqual(self.replies, [])

    def test_job_that_keeps_killing_workers_is_given_up(self):
        ch = self.run_msg(msg(), redelivered=True, headers={"x-attempt": 3})
        self.assertEqual(ch.published, [])
        self.assertEqual(ch.acks, [7])
        self.assertIsNone(self.replies[0][1]["validationLoss"])
        self.assertIn("lost", self.replies[0][1]["error"])


class ReadQueueTests(unittest.TestCase):
    def test_loop_does_not_recurse_and_does_not_pause(self):
        calls = {"n": 0}

        class Stop(BaseException):
            pass

        class FakeMQ:
            def __init__(self, *a):
                pass

            def consume(self, *a):
                calls["n"] += 1
                if calls["n"] >= 1000:
                    raise Stop()
                raise ConnectionError("down")

            def close(self):
                pass

        sleeps = []
        with mock.patch.object(worker, "RabbitMQ", FakeMQ), mock.patch.object(worker.time, "sleep", sleeps.append), \
                mock.patch.object(worker.traceback, "format_exc", lambda: ""):
            with self.assertRaises(Stop):
                worker.readQueue()
        self.assertEqual(calls["n"], 1000)               # far beyond Python's recursion limit
        self.assertTrue(all(s == 3 for s in sleeps))     # only the reconnect back-off


class TrainingTests(unittest.TestCase):
    """Real (tiny) trainings with TensorFlow."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.old = worker.CACHE_STORAGE
        worker.CACHE_STORAGE = self.root + "/"

    def tearDown(self):
        worker.CACHE_STORAGE = self.old
        shutil.rmtree(self.root, ignore_errors=True)

    def run_job(self, epochs, abort=None, rows=240):
        import numpy as np
        block = 64
        rng = np.random.default_rng(1)
        d = os.path.join(self.root, "train"); os.makedirs(d)
        X = rng.uniform(-1, 1, (rows, 2)); y = (X[:, :1] * 2 - X[:, 1:] + rng.normal(0, 0.05, (rows, 1)))
        for b, s in enumerate(range(0, rows, block)):
            item = {"xs": X[s:s + block].tolist(), "ys": y[s:s + block].tolist()}
            if b == 0: item["itemsCnt"] = rows
            json.dump(item, open(os.path.join(d, f"{b}.json"), "w"))
        shutil.copytree(d, os.path.join(self.root, "val"))
        build = ("import tensorflow as tf\n"
                 "def buildModel(w, shape):\n"
                 "    m = tf.keras.Sequential([tf.keras.layers.Input(shape=(2,)), tf.keras.layers.Dense(4, activation='relu'), tf.keras.layers.Dense(1)])\n"
                 "    m.compile(optimizer='adam', loss='mse'); return m\n")
        sources = {"trainingDataSetSource": {"host": "h", "path": "/p", "port": 1, "cache_id": "train", "cache_batch_size": block},
                   "validationDataSetSource": {"host": "h", "path": "/p", "port": 1, "cache_id": "val", "cache_batch_size": block}}
        data = {"phenotype": {"_id": "j", "epochs": epochs, "batchSize": 16}, "tensors": sources, "validationSplit": 0.2,
                "modelJson": {"buildModel": build}, "modelAbortThreshold": abort, "modelTrainingTimeThreshold": 0}
        with mock.patch.object(worker, "ds_gen", lambda s, o: _ds(s, o)), mock.patch.object(worker, "signalHeartbeat"), \
                mock.patch.dict(os.environ, {"JOB_NAME": "unit"}):
            return worker.processJob(data)

    def test_default_time_limit_trains_all_requested_epochs(self):
        res = self.run_job(epochs=5, abort=100)
        self.assertEqual(res["phenotype"]["epochs"], 5)
        self.assertTrue(res["modelJson"])
        self.assertTrue(res["validationLoss"] < 10)

    def test_patience_follows_modelAbortThreshold(self):
        seen = []
        real = worker.tf.keras.callbacks.EarlyStopping
        def spy(*a, **k):
            seen.append(k.get("patience")); return real(*a, **k)
        with mock.patch.object(worker.tf.keras.callbacks, "EarlyStopping", spy):
            res = self.run_job(epochs=3, abort=7)
            shutil.rmtree(self.root + "/train"); shutil.rmtree(self.root + "/val")
            self.run_job(epochs=3, abort=None)
        self.assertEqual(seen, [7, 5])                   # setting used; 5 only as the fallback
        self.assertGreaterEqual(res["phenotype"]["epochs"], 1)   # best epoch is reported 1-based


def _ds(source, options):
    ds = worker.DataSet(source["host"], source["path"], source["port"], source["cache_id"], source["cache_batch_size"], options)
    ds.download()
    return ds


if __name__ == "__main__":
    unittest.main()
