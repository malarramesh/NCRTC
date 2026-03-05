               
import os
import sys
import cv2
import math
import uuid
import time
import json
import base64
import requests
import statistics
import numpy as np
import use.drawing as drawing
from datetime import datetime, timedelta
from tracking.tracker.byte_tracker_yolox import BYTETracker
from use.alert_video import AlertVideo
from use.dbconnection import Db
from use.point_in_poly import point_in_poly
from use.stream import createFileVideoStream
import tritonclient.grpc as grpcclient
from tritonclient.utils import InferenceServerException
from triton_client.genderSh import GenderSHClient

MYSQL_IP = os.environ.get('SERVER_IP')
MYSQL_DB = os.environ.get('MYSQL_DB')
MYSQL_IP = os.environ.get('MYSQL_IP')

d = datetime.now()
prev_time = d.strftime('%Y-%-m-%-d_%H:%M:%S')




# ------------------------------------------------------
# Utils
# ------------------------------------------------------
from collections import deque, Counter
def __iou(boxA, boxB):
    """box format: [x1, y1, x2, y2]"""
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = inter_w * inter_h

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    union = areaA + areaB - inter_area
    return 0.0 if union <= 0 else inter_area / union

def _get_label_from_original(trk_bbox, dets, iou_th=0.3):
    matched = []

    for det in dets:
        det_box = det["xyxy"]
        det_prob = det["conf"]
        det_cls = det["cls"]

        if __iou(trk_bbox, det_box) >= iou_th:
            matched.append((det_cls, det_prob))

    matched.sort(key=lambda x: x[1], reverse=True)
    return matched


# ------------------------------------------------------
# Track Movement Manager
# ------------------------------------------------------
class TrackMovementManager:
    def __init__(self, movement_ratio=0.01):
        self.prev_centers = {}
        self.movement_ratio = movement_ratio

    def is_moving_too_much(self, track_id, bbox, frame_width):
        threshold = frame_width * self.movement_ratio
        x1, y1, x2, y2 = bbox

        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        current_center = (cx, cy)

        if track_id not in self.prev_centers:
            self.prev_centers[track_id] = current_center
            return False

        prev_cx, prev_cy = self.prev_centers[track_id]
        dist = math.sqrt((cx - prev_cx) ** 2 + (cy - prev_cy) ** 2)

        self.prev_centers[track_id] = current_center
        return dist > threshold


# ------------------------------------------------------
# Prediction Smoothing Manager
# ------------------------------------------------------
class PredSmoothingManager:
    def __init__(self, maxlen=10, min_history_ratio=0.4):
        self.maxlen = maxlen
        self.min_required = math.ceil(maxlen * min_history_ratio)
        self.history = {}

    def update_and_get_most_label(self, label_id, track_id):
        if track_id not in self.history:
            self.history[track_id] = deque(maxlen=self.maxlen)

        hist = self.history[track_id]
        hist.append(label_id)

        if len(hist) < self.min_required:
            return None

        return Counter(hist).most_common(1)[0][0]



class AgeGender:
    def __init__(self, timer, outstream, mysql_helper, algos_dict, elastic):
        self.outstream = outstream
        self.timer = timer
        self.attr = algos_dict
        self.es = elastic

        mysql_fields = [
            ['track_id', 'varchar(45)'],
            ['time', 'datetime'],
            ['alert', 'varchar(40)'],
            ['cam_id', 'varchar(45)'],
            ['cam_name', 'varchar(45)'],
            ['id_account', 'varchar(45)'],
            ['id_branch', 'varchar(45)']
        ]
        self.mysql_helper = mysql_helper
        self.mysql_helper.add_table('gender', mysql_fields)

        self.castSize = (640, 480)
        self.tracked = []
        self.alertvideo = AlertVideo()
        # self.gender = GenderSHClient("gender_al", 640, 640, "172.17.0.3:8001")
        self.gender = GenderSHClient("gender", 640, 640, "172.17.0.3:8001")
        self.yoloTrackers = BYTETracker()
        self.track_frame_count = {}
        self.alerted_ids = set()
        self.min_frames_for_alert = 5
        self.last_alert_time = time.time()  # track last alert timestamp
         
        self.cls_manager = PredSmoothingManager(maxlen=10, min_history_ratio=0.3)
        self.agg_total_count = 0

        self.male_ids = set()
        self.female_ids = set()
        self.gender_counted_ids = set()
        
        #size = (1280, 720)
        #self.out = cv2.VideoWriter("age_gender.avi", cv2.VideoWriter_fourcc(*'MJPG'),15 , size)
        #self.count = 0
        # -------------------------------
        # Timers
        # -------------------------------
        self.last_agg_reset_time = time.time()
        self.agg_reset_interval = 600    # 10 minutes
       
        self.alert_interval = 60 
        self.counted_track_ids = set()  

    # ---------- IMAGE ALERT ----------
    def send_img(self, frame, id_):
        date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/gender/{self.attr['camera_id']}/{date}_{id_}.jpg"
        imgPath = '/home' + imgName
        resizedFrame = cv2.resize(frame, self.castSize)
        drawing.saveImg(imgPath, resizedFrame)
        return imgName

    # ---------- VIDEO ALERT ----------
    def send_video(self, frame, id_):
        date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        videoName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/gender/{self.attr['camera_id']}/{date}_{id_}_video.mp4"
        videoPath = '/home' + videoName
        resizedFrame = cv2.resize(frame, (640, 360))
        self.alertvideo.trigger_alert(videoPath, videoName, 10)
        drawing.saveVideo(videoPath, resizedFrame)
        return videoName

    # ---------- MYSQL ENTRY ----------
    def send_mysql(self, date, uuid0, alert_text):
        mysql_values = [
            uuid0, date, alert_text, self.attr['camera_id'],
            self.attr['camera_name'], self.attr['id_account'], self.attr['id_branch']
        ]
        self.mysql_helper.insert_fast('gender', mysql_values)

        imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/gender/{self.attr['camera_id']}/{date}_{uuid0}.jpg"
        imgPath = '/home' + imgName

        mysql_values2 = (
            uuid0, 'GenderCount', date, date, 'NULL', self.attr['id_account'],
            self.attr['id_branch'], 1, self.attr['camera_name'],
            self.attr['camera_id'], imgPath, 'NULL', 'NULL'
        )
        self.mysql_helper.insert_fast('tickets', mysql_values2)

    # ---------- ALERT (OPTIONAL) ----------
    def send_alert(self, frame, alert_text):
        uuid0 = str(uuid.uuid4())
        date = self.timer.now.strftime('%Y-%m-%-d_%H:%M:%S')
        imgName = self.send_img(frame, uuid0)
        videoName = self.send_video(frame, uuid0)
        self.send_mysql(date, uuid0, alert_text)

    # ---------- MAIN RUN ----------

    def run(self, frame):
        current_time = time.time()
        #print("Frame shape:", frame.shape)

        # -------------------------------
        # Reset aggregates every 4 minutes
        # -------------------------------
        if current_time - self.last_agg_reset_time >= self.agg_reset_interval:
            self.gender_counted_ids.clear()
            self.male_ids.clear()
            self.female_ids.clear()
            self.last_agg_reset_time = current_time

        # -------------------------------
        # Draw ROIs
        # -------------------------------
        if self.attr.get('rois') is not None:
            drawing.draw_rois(frame, self.attr['rois'], (255, 0, 0))

        # -------------------------------
        # Detect and track
        # -------------------------------
        dets = self.gender.predict(frame)
        tracks = self.yoloTrackers.update(dets['gender'])

        # -------------------------------
        # Initialize frame-level counts
        # -------------------------------
        male_frame = 0
        female_frame = 0
        processing_frame = 0
        last_alert_data = None

        # -------------------------------
        # Process tracks
        # -------------------------------
        for track in tracks:
            x1, y1, x2, y2 = track.attr['xyxy']
            tid = int(track.id.split("_")[0])  # Normalize track ID
            cx = int((x1 + x2) / 2)

            # ROI filter
            if not point_in_poly(cx, y2, self.attr['rois']):
                continue

            # Get label probabilities
            cls_probs = _get_label_from_original(track.attr["xyxy"], dets["gender"], iou_th=0.35)

            if cls_probs:
                raw_cls, conf = cls_probs[0]
                label_id = 1 if raw_cls == "male" else 0
                smooth_label = self.cls_manager.update_and_get_most_label(label_id, tid)
            else:
                raw_cls = "unknown"
                conf = 0.0
                smooth_label = None

            # Confidence filter
            if conf < 0.90 or smooth_label is None:
                processing_frame += 1
                continue

            # -------------------------------
            # Aggregate counts (stable)
            # -------------------------------
            if tid not in self.gender_counted_ids:
                self.gender_counted_ids.add(tid)

                if smooth_label == 1:
                    self.male_ids.add(tid)
                    last_alert_data = ("Male", tid, conf)
                else:
                    self.female_ids.add(tid)
                    last_alert_data = ("Female", tid, conf)

            # -------------------------------
            # Frame-level visualization
            # -------------------------------
            if smooth_label == 1:
                bbox_color = (255, 0, 0)
                text = f"ID {tid}: Male"
                male_frame += 1
            else:
                bbox_color = (0, 0, 255)
                text = f"ID {tid}: Female"
                female_frame += 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, 2)
            drawing.putTexts(frame, [text], x1, y1, size=1, thick=1)

        # -------------------------------
        # Final aggregate counts
        # -------------------------------
        male_total = len(self.male_ids)
        female_total = len(self.female_ids)
        gender_agg_total = male_total + female_total

        # -------------------------------
        # Overlay counts on frame
        # -------------------------------
        drawing.putTexts(
                        frame,
                            [
                              
                            f" Total (Agg): {gender_agg_total}"
                            ],
                            900,690, size=1, thick=2, color=(0, 255, 255)
                                )

        # drawing.putTexts(frame,
        #         [
        #             f"Male Count: {male_frame}",
        #             f"Female Count: {female_frame}",
        #             f"Processing: {processing_frame}"
        #         ],
        #         30, 140, size=1, thick=2, color=(255, 255, 0)
        #                     )
        drawing.putTexts(frame, [f"Male Count: {male_frame}"], 900,600, size=1, thick=2, color=(0, 255, 0))
        drawing.putTexts(frame, [f"Female Count: {female_frame}"], 900, 630, size=1, thick=2, color=(0, 255, 0))
        drawing.putTexts(frame, [f"Processing: {processing_frame}"], 900, 660, size=1, thick=2, color=(0, 255, 0))

        # -------------------------------
        # Send alert every 1 minute
        # -------------------------------
        
        #if self.count >= 5055:
         ##  print("count :", count)
           # print("Video is ready")
          
        #else:
         ##  self.count+=1
           # print("Video is being written")
            #print(f"count {self.count}")
        
        
        if last_alert_data and current_time - self.last_alert_time >= self.alert_interval:
            gender, tid, conf = last_alert_data
            self.send_alert(frame, gender)
            self.last_alert_time = current_time

        # -------------------------------
        # Output frame
        # -------------------------------
        
        self.outstream.write(frame)





    
    
    """
        def run(self, frame):
        last_alert_data = None

        current_time = time.time()
        
        if current_time - self.last_agg_reset_time >= self.agg_reset_interval:
            self.gender_counted_ids.clear()
            self.male_ids.clear()
            self.female_ids.clear()
            self.last_agg_reset_time = current_time
        # Draw ROI
        drawing.draw_rois(frame, self.attr['rois'], (255, 0, 0))

        # Run YOLOv7 Gender model
        dets = self.gender.predict(frame)

        # Get tracker outputs
        tracks = self.yoloTrackers.update(dets['gender'])

        male_count = 0
        female_count = 0
        processing_count = 0
        current_track_ids = set()

        for track in tracks:
            x1, y1, x2, y2 = track.attr['xyxy']
            cls = track.attr['cls']
            conf = track.attr['conf']
            tid = track.id

            # ---------------------------
            # Sheinna's
            cls_probs = _get_label_from_original(track.attr["xyxy"], dets["gender"], iou_th=0.35)
            if len(cls_probs) > 0:
                raw_cls = cls_probs[0][0]
                _label_id = 1 if raw_cls == "male" else 0
                # smoothing the label
                smooth_label = self.cls_manager.update_and_get_most_label(_label_id, tid)
                conf = cls_probs[0][1]
            else:
                smooth_label = None
                raw_cls = "unknown"
                conf = 0.0


            # ---------------------------

     

            # Confidence filter
            if conf < 0.85:
                continue

            # ROI filter
            if not point_in_poly(int((x1 + x2) / 2), int(y2), self.attr['rois']):
                continue
            if tid not in self.counted_track_ids:
                self.agg_total_count += 1
                self.counted_track_ids.add(tid)
                last_alert_data = {
                                "cls": raw_cls,
                                "tid": tid,
                                "conf": conf
                                        }
            # Decision logic
            if smooth_label is None or raw_cls == "unknown":
                bbox_color = (150, 150, 150)
                text = f"ID: {tid} processing..."
                processing_count += 1
            elif smooth_label == 1:
                bbox_color = (255, 0, 0)
                text = f"ID: {tid} Male"
                male_count += 1
            else:
                bbox_color = (0, 0, 255)
                text = f"ID: {tid} Female"
                female_count += 1

            cv2.rectangle(frame, (x1, y1), (x2, y2), bbox_color, 2)
            drawing.putTexts(frame, [text], x1, y1, size=1, thick=1, color=(255, 255, 255))

        male_total = len(self.male_ids)
        female_total = len(self.female_ids)
        gender_agg_total = male_total + female_total
        print("TOTAL COUNT:",gender_agg_total)   
        # Show gender counts on frame
        drawing.putTexts(
            frame,
            [f"Males: {male_count}", f"Females: {female_count}", f"Processing: {processing_count}"],
            30, 80, size=1, thick=2, color=(0, 255, 0)
        )
        
        drawing.putTexts(
            frame,
            [f"Total Count: {gender_agg_total}"],
            30, 120,  # slightly below the previous texts
            size=1, thick=2, color=(0, 255, 255)
        )
        current_time = time.time()
        if (last_alert_data is not None and current_time - self.last_alert_time >= self.alert_interval and self.agg_total_count > 0):
            alert_frame = frame.copy()
            alert_text = (f"Gender: {last_alert_data['cls']}, "f"TrackID: {last_alert_data['tid']}, " f"Confidence: {last_alert_data['conf']:.2f}" )
            self.send_alert(frame, cls)
            self.last_alert_time = current_time
        # Optional: trigger summary alert if any detected
        if male_count > 0 or female_count > 0:
            summary_alert = f"Detected - Males: {male_count}, Females: {female_count}"
            # self.send_alert(frame, summary_alert)

        # Output frame to stream
        self.outstream.write(frame)
"""
