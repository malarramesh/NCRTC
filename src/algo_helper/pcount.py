
# Hiro Project 13/02/24

import os
import cv2
import uuid
import time
import matplotlib.pyplot as plt
from collections import deque
import use.drawing as drawing
import use.point_in_poly as point_in_poly
from use.nms import filter_overlap
from use.alert_video import AlertVideo ## FOR VIDEO ALERT
from datetime import datetime,timedelta
import random
import numpy as np

d = datetime.now()
prev_time = d.strftime('%Y-%-m-%-d_%H:%M:%S')

MYSQL_DB = os.environ.get('MYSQL_DB')
MYSQL_IP = os.environ.get('MYSQL_IP')

class Crowd:
    def __init__(self, timer, outstream, mysql_helper, algos_dict, elastic):
        self.outstream = outstream
        mysql_fields = [                                                                                                     
            ["id", "varchar(45)"],                                                                                           
            ["time","datetime"],                                                                                             
            ["cam_name","varchar(45)"],                                                                                      
            ["cam_id","varchar(45)"],                                                                                        
            ["id_account","varchar(45)"],                                                                                    
            ["id_branch", "varchar(45)"],
            ['people_count', 'int(11)']                                                                                   
            ]       
        
        self.mysql_helper = mysql_helper
        self.mysql_helper.add_table('crowd_count', mysql_fields)
        self.timer = timer
        self.attr = algos_dict
        self.last_sent = self.timer.now_t
        self.es = elastic
        self.pcount = 0
        self.time = 0
        self.track = []
        self.peopleCount = 0
        self.new_track = []
        self.people = 0
        self.aggpcount = 0
        self.atime = 0
        self.aggpeopleCount = 0
        self.tracked = []
        self.limit = 0
        self.alertVideo= AlertVideo()   ## FOR VIDEO ALERT
        self.tcount = 0
        self.d = 0
        size = (1280, 720)
        #self.out = cv2.VideoWriter("crowd_4.avi", cv2.VideoWriter_fourcc(*'MJPG'), 5, size)
        self.count = 0
        self.color = [random.randint(0, 255) for _ in range(3)]
        self.pts = [deque(maxlen=80) for _ in range(100000)]
    
    def send_es(self, index, date, imgName):     
        data = {}
        data['description'] = f'People Count at {date} at {self.attr["camera_name"]}'    
        data['filename'] = imgName
        data['time'] = date 
        data['cam_name'] = self.attr['camera_name']   
        data['algo'] = self.attr['algo_name'] 
        data['algo_id'] = self.attr['algo_id'] 
        self.es.index(index=index, body=data) 
        
    ## FOR IMAGE ALERT     
    def send_img(self, frame, date):
        #print(date)
        #date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        #imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/pc/{self.attr['camera_id']}/{date}_undefined.jpg"  
        imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/crowd_count/{self.attr['camera_id']}/{date}_undefined.jpg"
        #print("Inside send_img",imgName)
        #imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/crowd_count/{self.attr['camera_id']}/{date}_undefined.jpg"
        #print("SEND_IMG:",imgName)
        imgPath = '/home' + imgName 
        resizedFrame = cv2.resize(frame, (640, 480)) 
        drawing.saveImg(imgPath, resizedFrame)
        return imgName

    ## FOR VIDEO ALERT
    """
    def send_video(self,frame):
        date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        videoName= f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/pc/{self.attr['camera_id']}/{date}_undefined_video.mp4"
        videoPath = '/home' + videoName
        resizedFrame = cv2.resize(frame, (640,360))
        self.alertVideo.trigger_alert(videoPath,videoName,10) ## INCREASE OR DECREASE THE DUARATION (default is 10)
        drawing.saveVideo(videoPath, resizedFrame)
        return videoName
    """
    ## TO UPDATE DATABASE
    
    def send_alert(self, frame,pcount):
        #global prev_time
        #date = self.timer.now.strftime('%Y-%m-%d %H:%M:%S')

        #if abs(int(date[-2:]) - int(prev_time[-2:])) >= 5:  
        self.tcount += 1
        date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        d = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        uuid0 = str(uuid.uuid4())
        mysql_values1 = (uuid0, date, self.attr['camera_name'], self.attr['camera_id'],
                self.attr['id_account'], self.attr['id_branch'],pcount)
    
        date = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        date2 = date.replace(" ","_",1)
        imgName = f"/resources/{self.attr['id_account']}/{self.attr['id_branch']}/crowd_count/{self.attr['camera_id']}/{date2}_undefined.jpg"
        #print(imgName)
        imgPath = '/home' + imgName
        
        mysql_values2 = (uuid0, 'People Count', date, date, 'NULL', self.attr['id_account'],
                self.attr['id_branch'], 0, self.attr['camera_name'], self.attr['camera_id'], imgPath, 'NULL', 'NULL') #,self.attr['camera_name'])
        
        self.mysql_helper.insert_fast('crowd_count', mysql_values1) 
        if self.tcount == 1:
            self.mysql_helper.insert_fast('tickets',mysql_values2)
            
        prev_time = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        imgName = self.send_img(frame, date)
        
        #videoName = self.send_video(frame) ## FOR VIDEO ALERT
        #self.send_es('gmtc_searcher', date, imgName)


    def filterDets(self, personDets):
        dets_out = []
        for det in personDets:
            x1, y1, x2, y2 = det['xyxy']
            x, y, w, h = det['xywh']

            if det['conf'] < (0.01 * self.attr['atributes'][0]['conf']):
                continue
            if (x2 -x1)/(y2-y1) > 0.8 or (y2-y1)>(0.5*720):
                continue

            if self.attr['rois'] is None or point_in_poly.point_in_poly(x, y, self.attr['rois']):
                dets_out.append(det)
        return dets_out
    
    def run(self, frame, personDets, yoloTracks):
        # print("personDets", personDets)
        pcount = 0
        #pdets = []
        cmap = plt.get_cmap('tab20b')
        colors = [cmap(i)[:3] for i in np.linspace(0,1,20)]
        if (self.attr['rois'] is not None):
            drawing.draw_rois(frame, self.attr['rois'], (255,0,0))
        for i, det in enumerate(yoloTracks):
            x1, y1, x2, y2 = det.attr['xyxy']
            x, y, w, h = det.attr['xywh']
            #print(w)
            #pdets.append(det)
            texts = []
            #if w > 105: ## FINE TUNING NEEDED
            #    continue
            #if w >100 and  point_in_poly.point_in_poly(x, y2, self.attr['rois']):
            if point_in_poly.point_in_poly(x,y2,self.attr['rois']):
                #pdets.append(det)
                # print(det)
                pcount+=1
                track_id = det.id.split("_")
                track_id = track_id[0]
                color = colors[int(track_id) % len(colors)]
                color = [i * 255 for i in color]                                                                             
                texts.append('id:{}'.format(det.id[-3:]))
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                cv2.rectangle(frame, (x1,(y1-30)), (x1+len(track_id)*17,y1), color, -1)
                cv2.putText(frame, track_id, (x1, y1-10), 0, 0.75,(255, 255, 255), 2)
                center= (int((x1 + x2)/2), int((y1+y2)/2))
                track_id = int(track_id)
                self.pts[track_id].append(center)                                                                            
                for j in range(1, len(self.pts[track_id])):
                    if self.pts[track_id][j-1] is None or self.pts[track_id][j] is None:
                        continue
                    thickness = int(np.sqrt(64/float(j+1))*2)                                                                 
                #cv2.line(frame, (self.pts[track_id][j-1]), (self.pts[track_id][j]), color, thickness)                     
                track_new = det.id[-3:]
                if self.track == [] or track_new not in self.track:
                    self.track.append(track_new)
        #self.pcount = len()
        
        #self.pcount = len(yoloTracks)                                                                                        
        #self.time += 1 
        
        #if self.time > 10:  ## FINE TUNING NEEDED
            
            #self.peopleCount = self.pcount                                               
            #pcount = self.pcount 
            #self.time = 0        
        
        drawing.putTexts(frame, [f"Instantaneous Count: {pcount}"], 550, 50, size=1, thick=2, color=(255,255,255))                                                                                                                                  
        #if self.pcount >= 8:    ## FINE TUNING NEEDED                                                                                                                                              
            #drawing.putTexts(frame, ["Crowded!"], 150, 600, size=1.5, thick=2, color=(255,255,255))                                                                                                                                                                                                                       
        self.aggpcount = len(self.track)      
        self.atime += 1

        if self.atime > 60:
            self.aggpeopleCount = self.aggpcount
            
            
        drawing.putTexts(frame, [f"People Count: {self.aggpeopleCount}"], 30, 50, size=1, thick=2, color=(255,255,255))  
        
        if pcount >=1:# FINE TUNING NEEDED
            global prev_time
            date = self.timer.now.strftime('%Y-%m-%d %H:%M:%S')
            if abs(int(date[-2:]) - int(prev_time[-2:])) >= 10:
                self.send_alert(frame,self.aggpeopleCount) 
                prev_time = self.timer.now.strftime('%Y-%-m-%-d_%H:%M:%S')
        #self.alertVideo.updateVideo(frame) ## FOR VIDEO ALERT
        self.outstream.write(frame)     
       