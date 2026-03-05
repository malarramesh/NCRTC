# Hiro Project 13/02/24

import os
import ast
import ffmpeg
import numpy as np
import cv2
#cv2.setNumThreads(0)
import time
import sys
from datetime import datetime,timedelta
from elasticsearch import Elasticsearch
import tritonclient.grpc as grpcclient
import pkg_resources
# from use.tracking9 import Tracker
from tracking.tracker.byte_tracker_yolox import BYTETracker
# from jemas_bytetrack.byte_tracker import BYTETracker

from use.stream import createFileVideoStream
from use.mysql2 import Mysql
import sys
sys.path.append("/home/src")

#from triton_client.yolov7 import YoloV7Client
#from triton_client.yolov8 import YoloV8Client

#algos
#from algo_helper.Peoplecount import Crowd

###from algo_helper.anti_intrusion_mani import Antiintrusion  #working
#from algo_helper.vehicle_count import Vehicle

from algo_helper.Intrusion import Intrusion
from algo_helper.pcount import Crowd
# from algo_helper.enterExit import EntryExit
from algo_helper.FR_m import FR
from algo_helper.gender import AgeGender
from requests import post

import pytz
#timezone = pytz.timezone('Asia/Kolkata')
timezone = pytz.timezone('UTC')

#OUT_XY = (640,580)
OUT_XY = (640,640)
MYSQL_DB = os.environ.get('MYSQL_DB')
MYSQL_DB = 'multi_tenant'
MYSQL_IP = os.environ.get('MYSQL_IP')
ES_USER = "elastic"
ES_PASSWORD = "a73jhx59F0MC39OPtK9YrZOA"
ES_ENDPOINT = "https://e99459e530344a36b4236a899b32887a.westus2.azure.elastic-cloud.com:9243"
print("Attributes of grpcclient module:", dir(grpcclient))
try:
    version = pkg_resources.get_distribution("tritonclient").version
    print("@@@@@@@@@@@@@@@@@@@@@@@@@", version)
except pkg_resources.DistributionNotFound:
    print("tritonclient package is not installed.")
class Timer:
    def __init__(self):
        #self.now = datetime.now()
        self.now = datetime.now(timezone)
        #self.now = datetime.now(pytz.timezone("Asia/Singapore")).astimezone(pytz.utc)
        print("self.now:",self.now)
        self.now_t = time.time()
        #print("self.now_t:",self.now_t)
        self.count = 0
        self.dt = 0
        self.last_sent = {}

    def update(self):
       
        #self.now = datetime.utcnow() 
        self.now = datetime.now(timezone)
       
        self.count += 1
        self.dt = time.time() - self.now_t
        self.now_t = time.time()
        
        

    def hasExceed(self, name, duration):
        if name not in self.last_sent:
            self.last_sent[name] = self.now_t
            return False
        elif self.now_t - self.last_sent[name] > duration:
            self.last_sent[name] = self.now_t
            return True
        else:
            return False
    
names = ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']


class Yolo:
    def __init__(self):        
        ## Triton YoloV7
        self.input_height = 640#288
        self.input_width = 640#512
        self.model_name = "yolov8m"
        # Please check this function to change the triton_yolov7 default parameters
        self.triton_client, self.inputs, self.outputs = self.prepare_triton_yolov7(self.input_height, self.input_width, self.model_name)
        ## Tracker
        self.algoSize = (1280, 720)
        self.yoloTracker = {}
        
        
        for cls in ['person', 'truck']:
             
            
            self.yoloTracker[cls] = BYTETracker() #bytetracker
            
    def detect(self, frame):
        # 1. Prepare Input
        self.input_image_buffer = self.yolov7_preprocess(frame, [self.input_height, self.input_width])
        self.inputs[0].set_data_from_numpy(self.input_image_buffer)
        # 2. Detect
        detections = self.triton_client.infer(model_name=self.model_name,
                                            inputs=self.inputs,
                                            outputs=self.outputs,
                                            client_timeout=None)
        # 3. Post Processing Output
        yoloDets = self.yolov7_postprocess(detections)
        yoloDets = self.format(yoloDets)
        # print(yoloDets)
        return yoloDets

    def format(self, dets_all, mot=False):
        
        dets = {cls:[] for cls in {'person', 'truck'}}
        #print("dets..........",dets)
        for cls, conf, [x1, y1, x2, y2] in dets_all:
            conf *= 100
           
            if mot:
                det = [int(x1),int(y1),int(x2),int(y2),conf,cls]
                # print("......",det)
            else:
                det = {}
                det['conf'] = conf
                det['cls'] = cls
                det['xyxy'] = [x1,y1,x2,y2]
                h = int(y2 - y1)
                w = int(x2 - x1)
                x = int(x1 + w/2)
                y = int(y1 + h/2)
                det['xywh'] = [x,y,w,h]
                #print(det['cls'])
            
            if names[int(cls)] == 'person' and float(conf) > 40:                                                            
                dets['person'].append(det)   
            elif names[int(cls)] == 'truck' and float(conf) > 20:
                dets['truck'].append(det)
            
        return dets

    

    def track(self, dets_all):
        tracks_all = {}
        for cls, tracker in self.yoloTracker.items():
            detections_for_class = dets_all.get(cls, [])
            tracks = tracker.update(np.array(detections_for_class))
            tracks_all[cls] = tracks
        return tracks_all

    def yolov7_preprocess(self, image, input_shape):
        self.img_h, self.img_w = image.shape[:2]
        target_h, target_w = input_shape
        
        # Calculate scaling ratio (min ensures the whole image fits)
        self.ratio = min(target_w / self.img_w, target_h / self.img_h)
        new_unpad_w = int(round(self.img_w * self.ratio))
        new_unpad_h = int(round(self.img_h * self.ratio))
        
        # Calculate padding (offsets)
        self.offset_w = (target_w - new_unpad_w) / 2
        self.offset_h = (target_h - new_unpad_h) / 2

        # Resize and Padding
        img = cv2.resize(image, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
        
        top, bottom = int(round(self.offset_h - 0.1)), int(round(self.offset_h + 0.1))
        left, right = int(round(self.offset_w - 0.1)), int(round(self.offset_w + 0.1))
        
        # Add gray borders (114 is standard for YOLO)
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))

        # Standardize for Triton
        img = img.transpose((2, 0, 1))[::-1]  # BGR to RGB and HWC to CHW
        img = np.ascontiguousarray(img).astype(np.float32)
        img /= 255.0
        
        return np.expand_dims(img, axis=0)

    def yolov7_postprocess(self, results):
        num_dets = results.as_numpy("num_dets")[0][0]
        det_boxes = results.as_numpy("bboxes")[0][:num_dets].copy()
        det_scores = results.as_numpy("scores")[0][:num_dets].copy()
        det_classes = results.as_numpy("labels")[0][:num_dets].copy()

        detected_objects = []
        for i in range(num_dets):
            box = det_boxes[i]
            # 1. Subtract offsets (the padding)
            box[0] -= self.offset_w  # x1
            box[1] -= self.offset_h  # y1
            box[2] -= self.offset_w  # x2
            box[3] -= self.offset_h  # y2
            
            # 2. Rescale back to original image dimensions
            box /= self.ratio
            
            # 3. Clip to image boundaries to prevent boxes sticking out
            box[0] = max(0, min(box[0], self.img_w))
            box[1] = max(0, min(box[1], self.img_h))
            box[2] = max(0, min(box[2], self.img_w))
            box[3] = max(0, min(box[3], self.img_h))

            detected_objects.append([det_classes[i], det_scores[i], box.astype(int)])
            
        return detected_objects

    @staticmethod
    def prepare_triton_yolov7(input_height, input_width, model_name):
        INPUT_NAMES = ["images"]

        OUTPUT_NAMES = ['num_dets', 'bboxes', 'scores', 'labels']
        # Create server context.
        try:
            triton_client = grpcclient.InferenceServerClient(
                url="172.17.0.3:8001",
                verbose=False,
                ssl=False,                                     # Enable SSL encrypted channel to the server.
                root_certificates=False,                       # File holding PEM-encoded root certificates.
                private_key=None,                              # File holding PEM-encoded private key.
                certificate_chain=None)      # File holding PEM-encoded certicate chain.
        except Exception as e:
            print("context creation failed: " + str(e))
            sys.exit()

        # Health check.
        if not triton_client.is_server_live():
            print("FAILED: is_server_live")
            sys.exit(1)
        if not triton_client.is_server_ready():
            print("FAILED: is_server_ready")
            sys.exit(1)
        if not triton_client.is_model_ready(model_name):
            print("FAILED: is_model_ready")
            sys.exit(1)

        # Input Output Buffer
        inputs = []
        outputs = []
        inputs.append(grpcclient.InferInput(INPUT_NAMES[0], [1, 3, input_height, input_width], "FP32"))
        outputs.append(grpcclient.InferRequestedOutput(OUTPUT_NAMES[0]))
        outputs.append(grpcclient.InferRequestedOutput(OUTPUT_NAMES[1]))
        outputs.append(grpcclient.InferRequestedOutput(OUTPUT_NAMES[2]))
        outputs.append(grpcclient.InferRequestedOutput(OUTPUT_NAMES[3]))
        return triton_client, inputs, outputs


class OutStream:
    def __init__(self, outxy, output_path):
        self.output_path = output_path
        self.outxy = outxy
        self.process = (
            ffmpeg
            .input('pipe:', format='rawvideo', pix_fmt='bgr24', s='{}x{}'.format(outxy[0], outxy[1]))
            .output('{}'.format(output_path))
            .overwrite_output()
            .global_args('-loglevel', 'error')
            .run_async(pipe_stdin=True))

    def write(self, frame):
        frame = cv2.resize(frame, self.outxy, interpolation=cv2.INTER_NEAREST)
        self.process.stdin.write(frame)

class AlgosMan:
    def __init__(self, timer, cam_id, algos_dict):
        self.algos_func = {}
        self.mysql_helper = Mysql({"ip":MYSQL_IP, "user":'graymatics', "pwd":'graymatics', "db":MYSQL_DB, "table":" "})
        elastic = Elasticsearch([ES_ENDPOINT], http_auth=(ES_USER, ES_PASSWORD))
        #elastic = Elasticsearch(["https://search-graymatics-01-jesphdlkxfbucvt6ovyuwoyd6a.us-east-1.es.amazonaws.com"], http_auth=("admin", "Graymatics@123"))
        self.timer = timer
        
        
        
        mysql_fields = [
                ['id','varchar(40)'],
                ['type','varchar(40)'],
                ["createdAt","datetime"],
                ["updatedAt","datetime"],
                ["assigned","varchar(40)"],
                ["id_account","varchar(40)"], 
                ["id_branch","varchar(40)"],
                ["level","int(11)"], 
                ['reviewed',"varchar(45)"]
                ]
        self.mysql_helper.add_table('tickets', mysql_fields)

        if 'intrusion' in algos_dict:
            key = 'intrusion'
            outstream = OutStream(OUT_XY, algos_dict[key]['stream_in'])
            #print(f"{'*' * 15} Running Intrusion {'*' * 15}")
            self.algos_func[key] = Intrusion(timer, outstream, self.mysql_helper, algos_dict[key], elastic)
        
        if 'pcount' in algos_dict:
            key = 'pcount'
            outstream = OutStream(OUT_XY, algos_dict[key]['stream_in']) 
            self.algos_func[key] = Crowd(timer, outstream, self.mysql_helper,algos_dict[key], elastic)
        
          
        if 'enterExit' in algos_dict:
            key = 'enterExit'
            outstream = OutStream(OUT_XY, algos_dict[key]['stream_in']) 
            self.algos_func[key] = EntryExit(timer, outstream, self.mysql_helper,algos_dict[key], elastic)
        
        if 'fr' in algos_dict:
            key = 'fr'
            outstream = OutStream(OUT_XY, algos_dict[key]['stream_in'])
            self.algos_func[key] = FR(timer, outstream, self.mysql_helper,algos_dict[key], elastic)
        
        if 'gender' in algos_dict:
            key = 'gender'
            outstream = OutStream(OUT_XY, algos_dict[key]['stream_in'])
            self.algos_func[key] = AgeGender(timer, outstream, self.mysql_helper, algos_dict[key], elastic)
    
    def run(self, frame,yoloTracks, yoloDets):

        if 'intrusion' in self.algos_func:
            #print("INTRUSION VA !!!!!!!!!!!!!!")
            self.algos_func['intrusion'].run(frame.copy(),yoloTracks['person'])
        
        if 'pcount' in self.algos_func:
	        #print(yoloDets)
            self.algos_func['pcount'].run(frame.copy(),yoloDets['person'], yoloTracks['person'])
        
        if 'enterExit' in self.algos_func:
	        # print("ENtry Exit VA!!!!!!!!!!")
            self.algos_func['enterExit'].run(frame.copy(),yoloDets['person'], yoloTracks['person'])
        
        if 'fr' in self.algos_func: 
            self.algos_func['fr'].run(frame.copy())
        
        if 'gender' in self.algos_func:
            self.algos_func['gender'].run(frame.copy())

        if self.timer.hasExceed('all_algos',5):
            self.mysql_helper.commit_all()


def main(cam_dict):
    cam_id, input_path, algos_dict = cam_dict['camera_id'], cam_dict['rtsp_in'], cam_dict['algos']
    #print("algos dict - ", algos_dict)
    #alert_url = "http://smartview-app-db-1.cfz7zozpzlge.us-east-1.rds.amazonaws.com/"

    #fvs = createFileVideoStream('live', input_path, (1280,720), True, 0, skip=3)
    fvs = createFileVideoStream('video', input_path, (1280,720), True, 0, skip=1)
    
    yolo = Yolo()
    timer = Timer()
    #anpr_yolox = ANPR_Yolox()
    algosMan = AlgosMan(timer, cam_id, algos_dict)

    print('run_algo_test.py')

    #print(f"======>> Testing WS...")
    #from algo_helper.id_card_latest_ws import test_ws
    #test_ws()
    #print(f"\n\n\n\n\n")


    while True:
        
        timer.update()
        frame = fvs.read()
        yoloDets = yolo.detect(frame)
        # print("YOLODETS:",yoloDets)
        yoloTracks = yolo.track(yoloDets)
        # print("YOLOTRACKS:",yoloTracks)
        #anprDets = anpr_yolox.detect(frame)
        # print(yoloTracks['object'])
        #anprTracks = anpr_yolox.track(anprDets)
        algosMan.run(frame, yoloTracks,yoloDets)
        # print(".....algos man...")
        #algosMan.run(frame, yoloTracks, anprDets, yoloDets,anprTracks)
    
