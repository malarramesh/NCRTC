import cv2
import sys
import os
import uuid
from use.alert_video import AlertVideo
import use.drawing as drawing
from use.tracking9 import Tracker
from datetime import datetime, timedelta
import pytz
import time
import numpy as np

from algo_helper.fr_client import FaceRecognitionClient
from algo_helper.fd_client import FaceDetectionClient

MYSQL_DB = os.environ.get('MYSQL_DB')
MYSQL_IP = os.environ.get('MYSQL_IP')

class FR:
    def __init__(self, timer, outstream, mysql_helper, algos_dict, elastic):
        # self.fd_client = FaceDetectionClient()
        # self.fr_client = FaceRecognitionClient(self.fd_client)

        self.fd_client = FaceDetectionClient(server_url="localhost:8001")

        self.fr_client = FaceRecognitionClient(server_url="localhost:8001")

        self.fr_client.create_database(images_folder_path="/home/src/frDB/", output_prefix=".npy", output_path="/home/src/face_features/")
        today = datetime.now()
        # self.fr_client.load_database(f'/home/src/algo_helper/_npy_{today.day}_{today.month}_{today.year}/', output_prefix=".npy")
        self.fr_client.load_database("/home/src/face_features/", output_prefix=".npy")

        self.outstream = outstream
        self.tracker = Tracker((1280,720))
        self.average_len = 2
        self.trackedid = []
        self.alertvideo = AlertVideo()
        self.castSize = (640, 480)
        mysql_fields = [
            ['id','varchar(45)'],
            ['time','datetime'],
            ['name','varchar(45)'],
            ['gender','varchar(20)'],
            ['age','varchar(20)'],
            ['cam_id','varchar(45)'],
            ['cam_name','varchar(45)'],
            ['id_account','varchar(45)'],
            ['id_branch','varchar(45)'],
            ['emotion', 'varchar(45)'],
            ['profile_type', 'varchar(50)']
            ]
        # mysql_fields = [
        #     ['id','varchar(45)'],
        #     ['user_id','varchar(255)'],
        #     ['time','datetime'],
        #     ['event','varchar(20)'],
        #     ['name','varchar(255)'],
        #     ['camId','varchar(255)'],
        #     ['pName','varchar(255)'],
        #     ['id_account','varchar(255)'],
        #     ['id_branch','varchar(255)'],
        #     ['createdAt','datetime'],
        #     ['updatedAt','datetime'],
        #     ['cam_name', 'varchar(255)'],
        #     ['gender', 'varchar(255)'],
        #     ['age_group', 'varchar(255)'],
        #     ['emotion', 'varchar(255)'],
        #     ['category', 'varchar(255)']
        #     ]
        self.mysql_helper = mysql_helper
        self.mysql_helper.add_table('black_white_fr', mysql_fields)
        self.tcount =0
        self.timer = timer
        self.count = 0
        self.alert_count = {} 
        self.attr = algos_dict
        self.es = elastic
        self.classLists = {}
        self.tracked = []
        self.startTime = time.time()
        self.tcount = 0
        self.now_t = time.time()
        self.startTime = time.time()
        self.singapore_tz = pytz.timezone('Asia/singapore')
        # self.Kolkata_tz = pytz.timezone('Asia/Kolkata')
        self.names_so_far = {}
        self.alert_count = {}
        self.cutoff_time = datetime.strptime('17:00:00', '%H:%M:%S').time() 

    def send_img(self, frame, id_, date):
        imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/black_white_fr/{self.attr['camera_id']}/{date}_{id_}.jpg"
        imgPath = '/home' + imgName
        resizedFrame = cv2.resize(frame, (640,360))
        drawing.saveImg(imgPath, resizedFrame)
        
        return imgName
    
    def send_video(self, frame,id_, date):
        date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        videoName= f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/black_white_fr/{self.attr['camera_id']}/{date}_undefined_video.mp4"
        videoPath = '/home' + videoName
        self.alertvideo.trigger_alert(videoPath,videoName,70)
        drawing.saveVideo(videoPath, frame)

        return videoName
    
    def save_alert(self, frame, track, date, avg_name, avg_gender, avg_age, category, avg_emotion, avg_profile, cam_ip):
       if not (len(frame)==0):
            now_t = time.time()

            if now_t - self.startTime >60 or self.tcount == 0:
                self.startTime = time.time()
                self.tcount += 1
                uuid_ = str(uuid.uuid4())
                date = self.timer.now.strftime('%Y-%m-%d %H:%M:%S')
                date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
                imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/black_white_fr/{self.attr['camera_id']}/{date}_{uuid_}.jpg"
                imgPath = '/home' + imgName
                img = self.send_img(frame, uuid_, date)

                if img is not None:
                    img = self.send_img(frame, uuid_, date)
                    mysql_values = (uuid_, date, avg_name, avg_gender, avg_age,
                        self.attr['camera_id'], self.attr['camera_name'], self.attr['id_account'], self.attr['id_branch'], avg_emotion,category)
                    # print("mysql_FR:",mysql_values)
                    mysql_values2 = (uuid_, 'Face Detection', date, date, 'NULL', self.attr['id_account'], self.attr['id_branch'], 1, self.attr['camera_name'], self.attr['camera_id'], imgPath, 'NULL', 'NULL')                
                    self.mysql_helper.insert_fast('black_white_fr', mysql_values)
                    self.mysql_helper.insert_fast('tickets',mysql_values2)
                    
    def get_better_frame(self, frame, x1, y1, x2, y2):
        factor = 2
        # Calculate extended coordinates
        extended_y1 = int(y1 - (factor - 1) * (y2 - y1) / 2)
        extended_y2 = int(y2 + (factor - 1) * (y2 - y1) / 2)
        extended_x1 = int(x1 - (factor - 1) * (x2 - x1) / 2)
        extended_x2 = int(x2 + (factor - 1) * (x2 - x1) / 2)
        return frame[extended_y1:extended_y2, extended_x1:extended_x2]

    def run(self, frame):
        date = self.timer.now.strftime('%Y-%m-%d %H:%M:%S')
        cam_ip = None
        raw_frame = np.copy(frame)
        drawing.draw_rois(frame, self.attr['rois'], (255,0,0))

        frame_out = frame.copy()
        dets = self.fd_client.detect_faces(frame_out,with_features= True)
    
        for det in dets:
            # x1, y1, x2, y2 = det['xyxy']
            # conf = det['conf']
            # landmarks = det['facepoint']
            # features = det['feature']

            # # set FR conf here as param (e.g. thres = 0.35)
            # fr_conf, name, gender, age = self.fr_client.get_name('/home/src/frDB', features, thres=0.35)
            x1, y1, x2, y2 = det['xyxy']
            conf = det['conf']

            # Crop face from original frame
            face_crop = raw_frame[y1:y2, x1:x2]

            # Recognize face using ArcFace
            fr_conf, name, gender, age = self.fr_client.recognize_face(face_crop,thres=0.25)
            emotion = "TBD"

            # yolov5face face detections confidence
            if conf < 0.73:
                continue

            # Draw rectangle
            color = (0, 255, 0)  # Green box
            thickness = 2
            if name != 'Unknown':
                text = f"{name} - Hotlist"
                # text = f"{name}:{gender}:{age}:{emotion}: {conf:.2f}"
                cv2.rectangle(frame_out, (x1, y1), (x2, y2), (0, 0, 255), thickness)
                cv2.putText(frame_out, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                cropped_face = self.get_better_frame(raw_frame, x1, y1, x2, y2)

                self.save_alert(cropped_face, det, date, name, gender, age, "Hotlist", emotion, "Unathorized", cam_ip)
            else:
                text = f"{name}"
                # text = f"{name}:{gender}:{age}:{emotion}: {conf:.2f}"
                cv2.rectangle(frame_out, (x1, y1), (x2, y2), color, thickness)
                cv2.putText(frame_out, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        self.alertvideo.updateVideo(frame_out)        
        self.outstream.write(frame_out)

        return frame_out