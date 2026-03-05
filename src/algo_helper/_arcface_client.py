import cv2
cv2.setNumThreads(1)
import numpy as np
from tritonclient.grpc import InferenceServerClient, InferInput, InferRequestedOutput

from skimage import transform as trans
from sklearn.preprocessing import normalize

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


# ==========================
# Step 2: Define ArcFace client
# ==========================
class ArcFaceClient:
    # Step 2a: Initialize ArcFace Triton client
    def __init__(self, server_url='localhost:8001'):
        self.arcface_triton = TritonDetectionClient(
            server_url=server_url,
            model_name="arcface",
            input_name="input.1",
            output_name="1333",
            input_shape=(112, 112),
        )

    # Step 2b: Extract feature for a single face image
    def extract_feature(self, frame):
        feature = self.arcface_triton.infer(frame)
        feature = normalize(feature).flatten()
        return np.expand_dims(feature, axis=0)  # Shape: (1, 512)

    # Step 2c: Extract features from multiple detected faces
    def extract_feature_from_detections(self, frame, detections):
        xyxy = np.array([d['xyxy'] for d in detections], dtype=np.int32)
        facepoints = np.array([d['facepoint'] for d in detections], dtype=np.float32)
        faces_bgr_112, faces_rgb_224 = self._preprocess_xyxy_and_facepoint(frame, xyxy, facepoints)

        features = []
        for face_bgr_112 in faces_bgr_112:
            feature = self.extract_feature(face_bgr_112)
            features.append(feature.tolist())

        for det, feat in zip(detections, features):
            det['feature'] = feat
            
        return detections

    # Step 2d: Preprocess faces using bbox and landmarks
    def _preprocess_xyxy_and_facepoint(self, frame, xyxys, facepoints):
        faces_rgb_224 = []
        faces_bgr_112_uint8 = []
        for i in range(len(xyxys)):
            face = self.align_and_crop_face(frame, xyxys[i], facepoints[i], image_size=[224,224])
            faces_bgr_112_uint8.append(cv2.resize(face,(112,112)))
            faces_rgb_224.append(face[:,:,::-1]/128.0 - 1.0)
        return faces_bgr_112_uint8, np.array(faces_rgb_224)

    # Step 2e: Align and crop face
    @staticmethod
    def align_and_crop_face(img, bbox=None, landmark=None, image_size=[224,224], margin=44):
        M = None
        if landmark is not None:
            src = np.array([
                [30.2946, 51.6963],
                [65.5318, 51.5014],
                [48.0252, 71.7366],
                [33.5493, 92.3655],
                [62.7299, 92.2041]], dtype=np.float32) * 2
            if image_size[1] == 112:
                src[:,0] += 8.0
            dst = landmark.astype(np.float32)

            tform = trans.SimilarityTransform()
            tform.estimate(dst, src)
            M = tform.params[0:2,:]

        if M is None:
            if bbox is None:
                det = np.zeros(4, dtype=np.int32)
                det[0] = int(img.shape[1]*0.0625)
                det[1] = int(img.shape[0]*0.0625)
                det[2] = img.shape[1] - det[0]
                det[3] = img.shape[0] - det[1]
            else:
                det = bbox
            bb = np.zeros(4, dtype=np.int32)
            bb[0] = max(det[0]-margin/2, 0)
            bb[1] = max(det[1]-margin/2, 0)
            bb[2] = min(det[2]+margin/2, img.shape[1])
            bb[3] = min(det[3]+margin/2, img.shape[0])
            ret = img[bb[1]:bb[3], bb[0]:bb[2], :]
            if len(image_size) > 0:
                ret = cv2.resize(ret, (image_size[1], image_size[0]))
            return ret
        else:
            warped = cv2.warpAffine(img, M, (image_size[1], image_size[0]), borderValue=0.0)
            return warped


# ==========================
# Step 3: Main entry point
# ==========================
if __name__ == "__main__":
    # Step 3a: Initialize ArcFace client
    arcface_client = ArcFaceClient(server_url='localhost:8001')

    # Step 3b: Load test image
    test_img = cv2.imread('face.jpg')  # Replace with your image path

    # Step 3c: Extract feature vector
    feature = arcface_client.extract_feature(test_img)

    # Step 3d: Print feature information
    print("Extracted feature shape:", feature.shape)
    print("Feature vector:", feature)
