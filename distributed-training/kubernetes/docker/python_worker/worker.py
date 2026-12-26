import os
import shutil
import uuid
import pika
import tensorflow as tf
from pathlib import Path
import urllib.request
import json
import math
from datetime import datetime
from rabbitmq import RabbitMQ
import traceback
from utils import DictToObj
import time
from keras.src import callbacks
import importlib
import socket
from datetime import datetime, timedelta
import numpy as np

SETTINGS = { "TEST_MODE" : False}


CACHE_STORAGE = "./_runtime/cache/"
MODEL_STORAGE = "shared/models/"

#amqp://rabbitmq-service:5672
RABBITMQ_HOST = None #os.getenv('RABBITMQ_HOST', 'rabbitmq-service')
RABBITMQ_PORT = None #int(os.getenv('RABBITMQ_PORT', 5672))

inputQueue = None #os.environ["JOB_NAME"] + "-INPUT"
outputQueuePrefix = None #os.environ["JOB_NAME"] + "-OUTPUT"

def get_local_ip():
    """
    Retrieves the local IP address of the machine.
    """
    try:
        # Get the hostname of the local machine
        hostname = socket.gethostname()
        # Get the IP address associated with the hostname
        ip_address = socket.gethostbyname(hostname)
        return ip_address
    except socket.error as e:
        print(f"Error getting local IP address: {e}")
        return None

def guidGenerator():
    return str(uuid.uuid4())                                                  


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)

class CustomEarlyStopCallback(callbacks.Callback):   
    def __init__(self, model_training_time_threshold, baseline, phenotype, wguid):
        self.model_training_time_threshold = model_training_time_threshold
        self.baseline = baseline
        self.phenotype = phenotype
        self.wguid = wguid
        print(f"CustomEarlyStopCallback. model_training_time_threshold {model_training_time_threshold},  baseline {baseline}")
        self.training_start_time = datetime.now()
        self.epoch_time_start = datetime.now()
        self.stopped_epoch = 1

    def on_epoch_begin(self, epoch, logs=None):
        self.epoch_time_start = datetime.now()
    
    def on_epoch_end(self, epoch, logs=None):
        self.stopped_epoch = epoch + 1

        if self.model_training_time_threshold: # 0 or None: no limit
            time_delta = timedelta(seconds=self.model_training_time_threshold)
            if datetime.now() > self.training_start_time + time_delta:
                print(f"Model training timeout abort. Epoch {self.stopped_epoch}")
                print(f"Start Time {self.training_start_time} Threshold {self.training_start_time + time_delta}, now {datetime.now()}")
                print(f"self.model_training_time_threshold {self.model_training_time_threshold}")
                print(f"=======================================================================")
                self.model.stop_training = True
        if self.baseline is not None and ((logs.get('loss') is not None and logs.get('loss') > self.baseline) or (logs.get('val_loss') is not None and logs.get('val_loss') > self.baseline)):  
            print(f"Early threshold abort. Epoch {self.stopped_epoch} ")
            self.model.stop_training = True

        signalHeartbeat(self.phenotype["_id"], {
            "jobName": os.environ["JOB_NAME"], 
            "wguid": self.wguid, 
            "epoch": epoch,
            "loss": logs.get('loss'),
            "stop_training" : self.model.stop_training,
            "ip": get_local_ip()
        })

class DataSet:
    def __init__(self, host, path, port, cache_id, cache_batch_size, options):
            self.host = host
            self.path = path
            self.port = port
            self.cache_id = cache_id
            self.cache_batch_size = cache_batch_size
            self.index = 0
            defaultOptions = { 'first': 0, 'last': 0, 'batch_size': 32 }
            self.options = defaultOptions | options
            print(self.options)
            if (int(self.cache_batch_size) <= int(self.options["batch_size"])):
                raise Exception("cache_batch_size should always be bigger than options.batch_size")
            
            self.cacheFileDir = f"{CACHE_STORAGE}{self.cache_id}/"
            self.lastLoadedCacheBatch = None
            self.lastLoadedCacheBatchIndex = None
            self.shape = None
            
    
    def download(self):
         itemsCnt=0
         if(not os.path.isdir(self.cacheFileDir)):
              tmpFolderGuid = guidGenerator()
              self.cacheFileDir = f"{CACHE_STORAGE}{tmpFolderGuid}_{self.cache_id}/"
              path = Path(self.cacheFileDir)
              path.mkdir(parents=True, exist_ok=True)
              batch_index = 0
              separator= "?" if self.path.find('?')==-1 else "&"
              source_path = f"{self.path}{separator}index={batch_index}&cache_batch_size={self.cache_batch_size}"
              itemsCnt = 0
              res = { "done": False }
              while(not res["done"]):
                   print(f"http://{self.host}:{self.port}{source_path}")
                   res = json.loads(urllib.request.urlopen(f"http://{self.host}:{self.port}{source_path}").read())
                   with open(f"{self.cacheFileDir}{batch_index}.json", "w") as f:
                        f.write(res["value"])
                   itemsCnt += len(json.loads(res["value"])["xs"])
                   batch_index=batch_index+1
                   separator= "?" if self.path.find('?')==-1 else "&"
                   source_path = f"{self.path}{separator}index={batch_index}&cache_batch_size={self.cache_batch_size}"
                   if res["done"]:
                        with open(f"{self.cacheFileDir}0.json", "r+") as f:
                            firstBatch = json.loads(f.read())
                            firstBatch["itemsCnt"] = itemsCnt
                            f.seek(0)
                            f.write(json.dumps(firstBatch))
              try:
                   os.rename(self.cacheFileDir, f"{CACHE_STORAGE}{self.cache_id}/")
              except OSError:
                   # another worker sharing this folder finished the same download first
                   if not os.path.isdir(f"{CACHE_STORAGE}{self.cache_id}/"): raise
                   shutil.rmtree(self.cacheFileDir)
              self.cacheFileDir = f"{CACHE_STORAGE}{self.cache_id}/"
         if (itemsCnt==0):
            with open(f"{self.cacheFileDir}0.json", "r") as f:
                self.entierCacheBatch = json.loads(f.read())
                itemsCnt = self.entierCacheBatch["itemsCnt"]
                
         self.maxBatchIndex = math.floor(itemsCnt / self.options["batch_size"]) - 1

         self.minBatchIndex = 0       

         if (self.options["first"]):
              if SETTINGS["TEST_MODE"]:     
                self.options["first"] = 5

              self.maxBatchIndex = round(self.maxBatchIndex * self.options["first"] / 100)
                
         if (self.options["last"]):
              if SETTINGS["TEST_MODE"]:    
                self.options["last"] = 5
              
              self.minBatchIndex = round(self.maxBatchIndex * (100 - self.options["last"]) / 100) + 1  

         if not self.options["first"] and not self.options["last"] and SETTINGS["TEST_MODE"]:
             self.options["last"] = 1     
             self.minBatchIndex = round(self.maxBatchIndex * (100 - self.options["last"]) / 100) + 1      

         print(f"self.minBatchIndex: {self.minBatchIndex}, self.maxBatchIndex: {self.maxBatchIndex}, itemsCnt: {itemsCnt}")    

         if self.minBatchIndex > self.maxBatchIndex:
              raise Exception(f"not enough rows for one batch of {self.options['batch_size']} in this part of the data set")

         self.index = self.minBatchIndex
         self.__next__()
         self.index = self.minBatchIndex

    def __iter__(self):
         self.index = self.minBatchIndex
         return self

    def loadCacheBatch(self, cacheBatchIndex):
         if cacheBatchIndex != self.lastLoadedCacheBatchIndex:
              with open(f"{self.cacheFileDir}{cacheBatchIndex}.json", "r") as f:
                   self.lastLoadedCacheBatch = json.loads(f.read())
              self.lastLoadedCacheBatchIndex = cacheBatchIndex
         return self.lastLoadedCacheBatch

    def __next__(self):
          if self.index > self.maxBatchIndex:
               raise StopIteration
          targetCacheBatchIndex = math.floor(self.index * self.options["batch_size"] / self.cache_batch_size)
          indexWithinTheCacheBatch = ((self.index * self.options["batch_size"]) % self.cache_batch_size)
          entierCacheBatch = self.loadCacheBatch(targetCacheBatchIndex)
          last = indexWithinTheCacheBatch + self.options["batch_size"]
          batch = { "xs": entierCacheBatch["xs"][indexWithinTheCacheBatch:last], "ys": entierCacheBatch["ys"][indexWithinTheCacheBatch:last] }
          missing = self.options["batch_size"] - len(batch["xs"])
          if missing > 0:
                #since cache batch is bigger than a training batch
                #next cache batch should have enough items for the training batch
                entierCacheBatch = self.loadCacheBatch(targetCacheBatchIndex + 1)
                batch["xs"] = batch["xs"] + entierCacheBatch["xs"][:missing]
                batch["ys"] = batch["ys"] + entierCacheBatch["ys"][:missing]

          self.index=self.index+1
          if self.shape == None:
               vshape = tf.constant(batch["xs"]).shape.as_list()
               vshape[0] = None
               self.input_shape = tf.TensorShape(vshape)
               vshape = tf.constant(batch["ys"]).shape.as_list()
               vshape[0] = None
               self.output_shape = tf.TensorShape(vshape)               
            #    print(f"input shape: {self.input_shape}")
            #    print(f"output shape: {self.output_shape}")
          return batch["xs"],batch["ys"]


def trainModel(wguid, model, workerdata, trainDS, trainValidationDS, validationDS, patience=5):
    early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss',
                                                        patience=patience,
                                                        mode='min',
                                                        restore_best_weights=True)  
    
    custom_early_stopping = CustomEarlyStopCallback(workerdata.get("modelTrainingTimeThreshold"), workerdata.get("baseline"), workerdata["phenotype"], wguid)

    history = model.fit(trainDS, epochs=workerdata["phenotype"]["epochs"],
                        validation_data=trainValidationDS,
                        callbacks=[early_stopping, callbacks.TerminateOnNaN(), custom_early_stopping])  
    
    val_performance = model.evaluate(validationDS, return_dict=True)
    predictions = model.predict(validationDS)
    loss = val_performance["loss"]
    # the best weights are restored after training, so report the number of epochs that produced them
    epochs = early_stopping.best_epoch + 1
    print(f'adjusted epoch: original: {workerdata["phenotype"]["epochs"]}, new: {epochs}')
    workerdata["phenotype"]["epochs"] = epochs

    workerdata["phenotype"]["validationLoss"] = loss
    keras_model_path = f'{CACHE_STORAGE}{wguid}.keras'
    model.save(keras_model_path)
    jsonStr = None
    with open(keras_model_path, 'rb') as file:
        jsonStr = file.read().hex()  
    
    validationDS_labels = np.concatenate([y for x, y in validationDS], axis=0)

    predictionsJson = json.dumps([predictions,validationDS_labels], cls=NumpyEncoder)
    res = { "validationLoss": loss, "phenotype": workerdata["phenotype"], "predictionsJson": predictionsJson, "modelJson": jsonStr }

    return res

MAX_JOB_ATTEMPTS = 3
# A job is held until it is answered. RabbitMQ allows 30 minutes for that by default, too short for long trainings:
# raise consumer_timeout on the broker (see rabbitmq/rabbitmq-statefulset.yaml). RabbitMQ 4 rejects it as a queue argument.

def processJob(workerData):
    wguid = guidGenerator()
    print(f"Worker {wguid} started")
    batchSize = workerData["phenotype"]["batchSize"]
    trainSource = workerData["tensors"]["trainingDataSetSource"]
    validationSource = workerData["tensors"]["validationDataSetSource"]
    trainOptions = { "batch_size": batchSize, "first": (1-workerData["validationSplit"]) * 100 }
    trainValidationOptions = { "batch_size": batchSize, "last": workerData["validationSplit"] * 100 }
    validationOptions = { "batch_size": batchSize }

    def dataset(source, options):
        # DataSet changes its options, so each one gets a copy
        info = ds_gen(source, dict(options))
        return info, tf.data.Dataset.from_generator(generator=lambda: ds_gen(source, dict(options)),
            output_types=(tf.float32, tf.float32),
            output_shapes=(info.input_shape, info.output_shape))

    trainInfo, trainDS = dataset(trainSource, trainOptions)
    _, trainValidationDS = dataset(trainSource, trainValidationOptions)
    _, validationDS = dataset(validationSource, validationOptions)

    local_ns = {}
    exec(workerData["modelJson"]["buildModel"], None, local_ns)
    model = local_ns["buildModel"](workerData, trainInfo.input_shape)
    # modelAbortThreshold: epochs without improvement before training stops
    return trainModel(wguid, model, workerData, trainDS, trainValidationDS, validationDS, patience=workerData.get("modelAbortThreshold") or 5)

def replyFailure(phenotype, reason):
    # no modelJson and no loss: the sender treats this candidate as failed
    writeQueue(phenotype["_id"], { "validationLoss": None, "phenotype": phenotype, "error": str(reason) })

def handleMessage(ch, method, properties, body):
    try:
        workerData = json.loads(body.decode("utf-8"))["workerData"]
        phenotype = workerData["phenotype"]
        phenotype["_id"]
    except Exception:
        print("Unreadable job dropped")
        print(traceback.format_exc())
        ch.basic_ack(delivery_tag = method.delivery_tag)
        return

    # The job is acknowledged only once it is answered. If this worker dies first, RabbitMQ gives the job to
    # another worker, marked as redelivered. It is then sent again with a counter, so that a job which always
    # kills its worker is given up after MAX_JOB_ATTEMPTS.
    attempt = (properties.headers or {}).get("x-attempt", 1)
    if method.redelivered:
        attempt += 1
        if attempt > MAX_JOB_ATTEMPTS:
            replyFailure(phenotype, f"worker lost {MAX_JOB_ATTEMPTS} times")
        else:
            ch.basic_publish(exchange='', routing_key=inputQueue, body=body,
                             properties=pika.BasicProperties(delivery_mode=2, headers={ "x-attempt": attempt }))
        ch.basic_ack(delivery_tag = method.delivery_tag)
        return

    originalPhenotype = dict(phenotype)
    try:
        response = processJob(workerData)
        if not math.isfinite(response["validationLoss"]):
            raise ValueError(f"loss is {response['validationLoss']}")
    except Exception as job_err:
        print(traceback.format_exc())
        replyFailure(originalPhenotype, job_err)
    else:
        writeQueue(phenotype["_id"], response)
    ch.basic_ack(delivery_tag = method.delivery_tag)
    # free what TensorFlow keeps from this model
    tf.keras.backend.clear_session()

def readQueue():
    while True:
        rabbitmq = None
        try:
            rabbitmq = RabbitMQ(RABBITMQ_HOST, RABBITMQ_PORT)
            rabbitmq.consume(inputQueue, handleMessage)
        except Exception:
            print(traceback.format_exc())
            print("trying to re-establish connection")
            time.sleep(3)
        finally:
            try:
                rabbitmq.close()
            except Exception:
                pass

def writeQueue(id, tfjsJobResponse):
    outputQueue = f"{outputQueuePrefix}-{id}"
    rabbitmq = RabbitMQ(RABBITMQ_HOST, RABBITMQ_PORT)
    rabbitmq.publish(outputQueue, json.dumps(tfjsJobResponse))
    rabbitmq.close()  

def signalHeartbeat(id, data):
    # progress information only: a problem here must not stop the training
    heartbeatOutputQueue = f"{outputQueuePrefix}-{id}-heartbeat"
    try:
        rabbitmq = RabbitMQ(RABBITMQ_HOST, RABBITMQ_PORT)
        # keep only the latest heartbeat, and let the queue disappear an hour after its last use
        rabbitmq.publish(heartbeatOutputQueue, json.dumps(data), { "x-max-length": 1, "x-expires": 60 * 60 * 1000 })
        rabbitmq.close()
    except Exception:
        print(traceback.format_exc())

def ds_gen(data_source, options):
     trainDS = DataSet(data_source["host"], data_source["path"], data_source["port"], data_source["cache_id"], data_source["cache_batch_size"], options)
     trainDS.download()
     return trainDS

def optimizerBuilderFunction(optimizer, learningRate):
    print(f'optimizerBuilderFunction({optimizer}, {learningRate})')
    match optimizer:
         case "sgd":
              return tf.keras.optimizers.SGD(learning_rate=learningRate)
         case "adagrad":
              return tf.keras.optimizers.Adagrad(learning_rate=learningRate)
         case "adadelta":
              return tf.keras.optimizers.Adadelta(learning_rate=learningRate)
         case "adam":
              return tf.keras.optimizers.Adam(learning_rate=learningRate)
         case "adamax":
              return tf.keras.optimizers.Adamax(learning_rate=learningRate)
         case "rmsprop":
              return tf.keras.optimizers.RMSprop(learning_rate=learningRate)  

def initializers(initializer):
    match initializer:
        case 'leCunNormal':
            return tf.keras.initializers.LecunNormal()
        case 'glorotNormal':
            return tf.keras.initializers.GlorotNormal()
        case 'glorotUniform':
            return tf.keras.initializers.GlorotUniform()
        case 'heNormal':
            return tf.keras.initializers.HeNormal()
        case 'heUniform':
            return tf.keras.initializers.HeUniform()
        case 'leCunUniform':
            return tf.keras.initializers.LecunUniform()
        case 'randomNormal':
            return tf.keras.initializers.RandomNormal()       
        case 'randomUniform':
            return tf.keras.initializers.RandomUniform()    
        case 'truncatedNormal':
            return tf.keras.initializers.TruncatedNormal()    
        case 'varianceScaling':
            return tf.keras.initializers.VarianceScaling()                                                                    

def lossBuilderFunction(loss):
     match loss:
          case "binaryCrossentropy":
             return tf.keras.losses.BinaryCrossentropy()
          case "meanAbsoluteError":
             return tf.keras.losses.MeanAbsoluteError()
          case "meanSquaredError":
             return tf.keras.losses.MeanSquaredError()

def main():  
    global SETTINGS, RABBITMQ_HOST, RABBITMQ_PORT, inputQueue, outputQueuePrefix
    print(f"main() -> SETTINGS: {SETTINGS}")

    if SETTINGS["TEST_MODE"]:
        RABBITMQ_HOST = os.getenv('RABBITMQ_HOST', '127.0.0.1')
        RABBITMQ_PORT = int(os.getenv('RABBITMQ_PORT', 30000))        
    else:
        RABBITMQ_HOST = os.getenv('RABBITMQ_HOST', 'rabbitmq-service')
        RABBITMQ_PORT = int(os.getenv('RABBITMQ_PORT', 5672))
    inputQueue = os.environ["JOB_NAME"] + "-INPUT"
    outputQueuePrefix = os.environ["JOB_NAME"] + "-OUTPUT"
    print(f"inputQueue: {inputQueue}")
    print(f"outputQueuePrefix: {outputQueuePrefix}")
    readQueue()