# Hiro Project 13/02/24

import os
import cv2
import numpy as np
import uuid
import use.drawing as drawing
from datetime import datetime
from datetime import timedelta
import matplotlib.pyplot as plt 
from collections import deque
from use.point_in_poly import point_in_poly
from use.nms import filter_overlap


MYSQL_DB = os.environ.get('MYSQL_DB')
MYSQL_IP = os.environ.get('MYSQL_IP')

class Intrusion:
    def __init__(self, timer, outstream, mysql_helper, algos_dict, elastic):
        self.outstream = outstream
        mysql_fields = [
            ["time","datetime"],
            ["camera_name","varchar(40)"],
            ["zone", "int(10)"],
            ["track_id", "varchar(45)"],
            ['cam_id','varchar(40)'],
            ['id_account','varchar(40)'],
            ['id_branch','varchar(40)'],
            ['id','varchar(40)']]
        self.mysql_helper = mysql_helper
        self.mysql_helper.add_table('intrude', mysql_fields)
        self.timer = timer
        self.attr = algos_dict
        self.last_sent = self.timer.now_t
        self.es = elastic
        #print("ELASTIC SEARCH VALUE:",self.es)
        self.castSize = (640, 480)
        self.pts = [deque(maxlen=70) for _ in range(5000)]
        self.track_id = []
        #self.alertvideo = AlertVideo()
        self.tcount = 0
        self.last_alert_time = None
        self.time_threshold = timedelta(minutes=20)
        self.last_alert_times = {}
        #self.roi = [[[597, 191], [700, 173], [1274, 379], [1269, 704], [925, 714]]]
        #self.pts = {}
        #self.gender = Gender()
#        self.alertTrinity = AlertTrinity()
#        output_file = 'Video7_Intrusion.avi'
#        self.out = cv2.VideoWriter(output_file, cv2.VideoWriter_fourcc(*'XVID'), 10,(640,360))

    def send_es(self, index, date, imgName):
        #print("SEND_ES INDEX :",index)
        #print("DATE :",date)
        #print("SEND_ES IMAGE NAME :",imgName)
        data = {}
        data['description'] = f'Intrusion  detected at {date} at {self.attr["camera_name"]}'
        #data['filename'] = imgName
        data['filename'] = imgName.replace('/resources/', '')
        #data['videoname'] = videoName.replace('/resources/','')        
        data['time'] = date
        data['cam_name'] = self.attr['camera_name']
        data['algo'] = self.attr['algo_name']
        data['algo_id'] = self.attr['algo_id']
              
        #self.es.index(index=index, body=data)
        

    def send_img(self, frame,track_id):
        date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        #print("DATE FORMAT INSIDE SEND_IMG INTRUSION ",date )
        imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/intrude/{self.attr['camera_id']}/{date}_{track_id}_zone0.jpg"
        # print("INTRUSION SCRIPT IMGNAME VALUES :",imgName)
        imgPath = '/home' + imgName
        resizedFrame = cv2.resize(frame, self.castSize)
        drawing.saveImg(imgPath, resizedFrame)
        return imgName

   

    def send_alert(self, track, frame, date, uuid0, track_id):
        date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        self.tcount += 1

        # Check if the last alert time for this track_id is None or exceeds the time threshold
        if track_id not in self.last_alert_times or (datetime.now() - self.last_alert_times[track_id]) > self.time_threshold:
            # Store the current time as the last alert time for this track_id
            self.last_alert_times[track_id] = datetime.now()

            mysql_values = [date, self.attr['camera_name'], 0, track.id, self.attr['camera_id'], self.attr['id_account'], self.attr['id_branch'], uuid0]
            self.mysql_helper.insert_fast('intrude', mysql_values)
            imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/intrude/{self.attr['camera_id']}/{date}_{track_id}_zone0.jpg"
            imgPath = '/home' + imgName
            
            mysql_values2 = (uuid0, 'intrude', date, date, 'NULL', self.attr['id_account'], self.attr['id_branch'], 2, self.attr['camera_name'], self.attr['camera_id'], imgPath, 'NULL', 'NULL',)
            self.mysql_helper.insert_fast('tickets', mysql_values2)
            imgName = self.send_img(frame, track_id)

  
           


    def run(self, frame, yoloTracks):
        date = self.timer.now.strftime('%Y-%m-%d %H:%M:%S')
        peopleCount = 0
        
        if (self.attr['rois'] is not None):
            drawing.draw_rois(frame, self.attr['rois'], (255,0,0))

        for i, track in enumerate(yoloTracks): 
            x1,y1,x2,y2 = track.attr['xyxy']
            x,y,w,h = track.attr['xywh']
            if w > 1000:
                continue
            if point_in_poly(x, y, self.attr['rois']):
                uuid0 = str(uuid.uuid4())
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,255), 2)
                drawing.putTexts(frame, [track.id[-3:]], x1,y1, size=0.8, thick=1, color=(0,255,255)) 
                drawing.putTexts(frame, ["INTRUSION DETECTED!!"], 500, 50, size=1.5, thick=2, color=(0,0,255))
                self.send_alert(track, frame, date, uuid0, track.id)
      
        self.outstream.write(frame)
       
