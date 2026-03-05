def yolov7_postprocess(self, results):
        # Add .copy() to ensure the arrays are writable
        num_dets = results.as_numpy("num_dets")[0][0]
        det_boxes = results.as_numpy("bboxes")[0][:num_dets].copy() 
        det_scores = results.as_numpy("scores")[0][:num_dets].copy()
        det_classes = results.as_numpy("labels")[0][:num_dets].copy()

        detected_objects = []
        for i in range(num_dets):
            # Now you can modify 'box' because det_boxes is a writable copy
            box = det_boxes[i]
            
            # 1. Subtract offsets (the padding)
            box[0] -= self.offset_w  # x1
            box[1] -= self.offset_h  # y1
            box[2] -= self.offset_w  # x2
            box[3] -= self.offset_h  # y2
            
            # ... (rest of the logic remains the same)