import cv2
cv2.setNumThreads(1)
import numpy as np
from tritonclient.grpc import InferenceServerClient, InferInput, InferRequestedOutput


class TritonDetectionClient:
    """
    Generic Triton client for TensorRT model inference.
    
    Handles preprocessing, inference, and communication with Triton server.
    """
    def __init__(self, server_url, model_name, input_name, output_name, input_shape):
        self.model_name = model_name
        self.input_name = input_name
        self.output_name = output_name
        self.input_shape = input_shape
        
        try:
            # Create Triton client
            self.triton_client = InferenceServerClient(url=server_url)
            
            # Check if server is live
            if not self.triton_client.is_server_live():
                raise ConnectionError(f"Triton server at {server_url} is not live")
            
            # Check if server is ready
            if not self.triton_client.is_server_ready():
                raise ConnectionError(f"Triton server at {server_url} is not ready")
            
            # Check if model is ready
            if not self.triton_client.is_model_ready(model_name):
                raise ConnectionError(f"Model '{model_name}' is not ready on Triton server")
                
            print(f"✅ Successfully connected to Triton server at {server_url}")
            print(f"✅ Model '{model_name}' is ready for inference")
            
        except Exception as e:
            print(f"❌ Failed to connect to Triton server at {server_url}")
            print(f"❌ Error: {str(e)}")
            print(f"💡 Please ensure:")
            print(f"   - Triton server is running on {server_url}")
            print(f"   - Model '{model_name}' is available in the model repository")
            print(f"   - Network connectivity to the server")
            raise

    def _preprocess(self, image):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized_image = cv2.resize(image, self.input_shape)
        normalized_image = resized_image / 255.0
        transposed_image = np.transpose(normalized_image, (2, 0, 1)).astype(np.float32)
        return np.expand_dims(transposed_image, axis=0)

    def infer(self, frame):
        preprocessed_frame = self._preprocess(frame)
        inputs = [InferInput(self.input_name, preprocessed_frame.shape, "FP32")]
        inputs[0].set_data_from_numpy(preprocessed_frame)
        outputs = [InferRequestedOutput(self.output_name)]
        results = self.triton_client.infer(model_name=self.model_name, inputs=inputs, outputs=outputs)
        return results.as_numpy(self.output_name)

    def infer_without_preprocess(self, frame):
        inputs = [InferInput(self.input_name, frame.shape, "FP32")]
        inputs[0].set_data_from_numpy(frame)
        outputs = [InferRequestedOutput(self.output_name)]
        results = self.triton_client.infer(model_name=self.model_name, inputs=inputs, outputs=outputs)
        return results.as_numpy(self.output_name)


class FaceDetectionClient:
    def __init__(self, server_url='localhost:8001'):
        self.yolo_face_det = TritonDetectionClient(
            server_url=server_url,
            model_name = "yolov5s_face",
            input_name = "input",
            output_name = "output",
            input_shape = (640, 640),
        )

    def _xywh2xyxy(self, boxes):
        """Convert [x_center, y_center, width, height] to [x1, y1, x2, y2]"""
        x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)

    def _iou(self, box1, box2):
        """Compute IoU between two sets of boxes."""
        x1 = np.maximum(box1[:, 0], box2[:, 0])
        y1 = np.maximum(box1[:, 1], box2[:, 1])
        x2 = np.minimum(box1[:, 2], box2[:, 2])
        y2 = np.minimum(box1[:, 3], box2[:, 3])

        inter_area = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        box1_area = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
        box2_area = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
        union_area = box1_area + box2_area - inter_area

        return inter_area / (union_area + 1e-6)  # Avoid division by zero

    def _nms(self, boxes, scores, iou_thres=0.45):
        """Perform Non-Maximum Suppression (NMS)."""
        indices = scores.argsort()[::-1]  # Sort by confidence score (highest first)
        keep = []
        
        while indices.size > 0:
            i = indices[0]
            keep.append(i)

            if len(indices) == 1:
                break

            ious = self._iou(boxes[indices[1:]], boxes[i:i+1])  # Compute IoU with the highest score box
            indices = indices[1:][ious < iou_thres]  # Keep only boxes with IoU below threshold
        
        return np.array(keep)

    def _non_max_suppression_face(self, predictions, conf_thres=0.25, iou_thres=0.45):
        """
        Perform NMS on YOLO face detection results.
        Returns bounding boxes in the format [x1, y1, x2, y2, conf].
        """
        output = []

        for pred in predictions:
            # Keep detections with confidence > conf_thres
            conf_mask = pred[:, 4] > conf_thres
            pred = pred[conf_mask]
            if pred.shape[0] == 0:
                continue

            # Convert box format (center x, center y, width, height) -> (x1, y1, x2, y2)
            boxes = self._xywh2xyxy(pred[:, :4])
            scores = pred[:, 4]
            landmarks = pred[:, 5:15]

            # Apply NMS
            keep_indices = self._nms(boxes, scores, iou_thres)

            # Stack everything to return [x1, y1, x2, y2, conf, lm1_x, lm1_y, ..., lm5_x, lm5_y]
            kept_boxes = boxes[keep_indices]
            kept_scores = scores[keep_indices].reshape(-1, 1)
            kept_landmarks = landmarks[keep_indices]
            detections = np.hstack((kept_boxes, kept_scores, kept_landmarks))
            output.append(detections)

        return output  # List of filtered bounding boxes per image

    def _scale_bbox_to_original(self, x1, y1, x2, y2, W_original, H_original, W_resized=640, H_resized=640):
        """
        Converts bounding box coordinates from resized image (640x640) back to the original image size.
        
        :param x1, y1, x2, y2: Bounding box coordinates in resized image.
        :param W_original, H_original: Width and height of the original image.
        :param W_resized, H_resized: Width and height of the resized image (default 640x640).
        :return: Bounding box (x1, y1, x2, y2) in original image coordinates.
        """
        scale_x = W_original / W_resized
        scale_y = H_original / H_resized

        x1 = int(x1 * scale_x)
        y1 = int(y1 * scale_y)
        x2 = int(x2 * scale_x)
        y2 = int(y2 * scale_y)

        return x1, y1, x2, y2

    def _scale_point_to_original(self, x, y, W_orig, H_orig, W_resized=640, H_resized=640):
        # If your network resizes to fixed dimensions like 640x480:
        scale_x = W_orig / W_resized
        scale_y = H_orig / H_resized
        return x * scale_x, y * scale_y

    def detect_faces(self, frame,with_features=True):
        H_original, W_original = frame.shape[:2]
        prediction = self.yolo_face_det.infer(frame)
        result = self._non_max_suppression_face(prediction, conf_thres=0.25, iou_thres=0.45)
        detected_faces = []

        if len(result) == 0:
            return detected_faces

        for box in result[0]:
            x1, y1, x2, y2, conf = box[:5]
            landmarks = box[5:]

            x1, y1, x2, y2 = self._scale_bbox_to_original(x1, y1, x2, y2, W_original, H_original)

            scaled_landmarks = []
            for i in range(0, len(landmarks), 2):
                lm_x, lm_y = landmarks[i], landmarks[i+1]
                lm_x, lm_y = self._scale_point_to_original(lm_x, lm_y, W_original, H_original)  # scale to original size
                scaled_landmarks.append(np.array([int(lm_x), int(lm_y)], dtype=np.float32))

            det = {
                'conf': conf,
                'xyxy': (int(x1), int(y1), int(x2), int(y2)),                    
                'facepoint': np.array(scaled_landmarks, dtype=np.float32)
            }

            detected_faces.append(det)

        return detected_faces
    

if __name__ == "__main__":
    test_img = cv2.imread('test.png') 
    fd_client = FaceDetectionClient(server_url='localhost:8001')
    result = fd_client.detect_faces(test_img)
    print("Detected faces:", result)
   
