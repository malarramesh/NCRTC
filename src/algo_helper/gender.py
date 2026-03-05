import cv2
import numpy as np
import time
import uuid
from datetime import datetime
import pytz

from algo_helper.fd_client import FaceDetectionClient
from algo_helper.age_gender_emotion_client import AgeGenderEmotionClient

import use.drawing as drawing
from use.alert_video import AlertVideo


class AgeGender:

    def __init__(self, timer, outstream, mysql_helper, algos_dict, elastic):

        self.fd_client = FaceDetectionClient(server_url="localhost:8001")

        self.age_gender_client = AgeGenderEmotionClient(server_url="localhost:8001")

        self.outstream = outstream
        self.timer = timer
        self.mysql_helper = mysql_helper
        self.attr = algos_dict
        self.es = elastic

        self.alertvideo = AlertVideo()

        self.startTime = time.time()
        self.tcount = 0

        mysql_fields = [
            ['track_id','varchar(45)'],
            ['time','datetime'],
            ['alert','varchar(45)'],
            ['cam_id','varchar(45)'],
            ['cam_name','varchar(45)'],
            ['id_account','varchar(45)'],
            ['id_branch','varchar(45)']
        ]

        self.mysql_helper.add_table('gender', mysql_fields)
        

    # ------------------------------------------------

    def send_img(self, frame, id_, date):
        date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')

        imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/gender/{self.attr['camera_id']}/{date}_{id_}.jpg"
        imgPath = '/home' + imgName
        # print(imgPath)
        resizedFrame = cv2.resize(frame, (640,360))

        drawing.saveImg(imgPath, resizedFrame)

        return imgName

    # ------------------------------------------------

    def save_alert(self, frame, gender, age, emotion):
        date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')

        now_t = time.time()

        if now_t - self.startTime > 60 or self.tcount == 0:

            self.startTime = time.time()
            self.tcount += 1

            uuid_ = str(uuid.uuid4())

            # date = self.timer.now.strftime('%Y-%m-%d %H:%M:%S')

            # img = self.send_img(frame, uuid_, date)
            # print("save_alert",img)

            mysql_values = (
                uuid_,
                date,
                gender,
                self.attr['camera_id'],
                self.attr['camera_name'],
                self.attr['id_account'],
                self.attr['id_branch']
            )

            self.mysql_helper.insert_fast('gender', mysql_values)
            
            imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/gender/{self.attr['camera_id']}/{date}_{uuid_}.jpg"
            imgPath = '/home' + imgName
            
            mysql_values2 = (
            uuid_, 'GenderDetection', date, date, 'NULL', self.attr['id_account'],
            self.attr['id_branch'], 1, self.attr['camera_name'],
            self.attr['camera_id'], imgPath, 'NULL', 'NULL')
            
            self.mysql_helper.insert_fast('tickets', mysql_values2)
            imgName = self.send_img(frame, uuid_,date)


    # ------------------------------------------------

    def run(self, frame):

        raw_frame = frame.copy()

        drawing.draw_rois(frame, self.attr['rois'], (255,0,0))

        frame_out = frame.copy()

        dets = self.fd_client.detect_faces(frame_out, with_features=False)

        for det in dets:

            x1, y1, x2, y2 = det['xyxy']
            conf = det['conf']

            if conf < 0.7:
                continue

            face_crop = raw_frame[y1:y2, x1:x2]

            try:

                results = self.age_gender_client.classify(face_crop)

                gender = results["gender"]["cls"]
                age = results["age"]["cls"]
                emotion = results["emotion"]["cls"]

            except:
                continue

            label = f"{gender} | {age} | {emotion}"

            cv2.rectangle(frame_out, (x1,y1), (x2,y2), (0,255,0), 2)

            cv2.putText(
                frame_out,
                label,
                (x1, y1-5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0,255,0),
                2
            )

            cropped_face = raw_frame[y1:y2, x1:x2]

            self.save_alert(cropped_face, gender, age, emotion)

        self.alertvideo.updateVideo(frame_out)

        self.outstream.write(frame_out)

        return frame_out