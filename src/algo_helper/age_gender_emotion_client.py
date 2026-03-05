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

class AgeGenderEmotionClient:
    """
    Client for age, gender, and emotion classification using Triton Inference Server.
    
    Args:
        server_url (str): Triton server GRPC URL (default: 'localhost:18001')
    
    Attributes:
        class_list (dict): Mapping of model outputs to human-readable class names
            - age: ['Infant', 'Child', 'Teen', 'Young Adult', 'Adult', 'Middle Age', 'Senior']
            - gender: ['Male', 'Female'] 
            - emotion: ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
    """
    def __init__(self, server_url='localhost:8001'):
        # Set up ZeroMQ context and socket
        self.age_client = TritonDetectionClient(
            server_url=server_url,
            model_name="age",
            input_name="input_1_1/input_1/Identity:0",
            output_name="fc_output/Softmax:0",
            input_shape=(224, 224)
        )
        self.gender_client = TritonDetectionClient(
            server_url=server_url,
            model_name="gender",
            input_name="input_tensor:0",
            output_name="fc_output/Softmax:0",
            input_shape=(224, 224)
        )
        self.emotion_client = TritonDetectionClient(
            server_url=server_url,
            model_name="emotion",
            input_name="input_1:0",
            output_name="combined_0:0",
            input_shape=(224, 224)
        )

        # Define categories for age, gender, emotion
        self.class_list = {
            'gender': ['Male', 'Female'],
            'age': ['Infant', 'Child', 'Teen', 'Young Adult', 'Adult', 'Middle Age', 'Senior'],
            'emotion': ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise'] 
        }

    def classify(self, face_crop):
        """
        Classify age, gender, and emotion for a single cropped face image.
        
        Args:
            face_crop (numpy.ndarray): Cropped face image in BGR format
        
        Returns:
            dict: Classification results containing:
                - 'age': {'cls': str, 'prob': float}
                - 'gender': {'cls': str, 'prob': float} 
                - 'emotion': {'cls': str, 'prob': float}
        
        Example:
            Input: cropped face image (numpy array)
            Output: {
                'age': {'cls': 'Adult', 'prob': 0.85},
                'gender': {'cls': 'Male', 'prob': 0.92},
                'emotion': {'cls': 'Happy', 'prob': 0.78}
            }
        """
        # Preprocess the cropped face
        preprocessed_frame = self.age_client._preprocess(face_crop)
        
        # Get predictions from all three models
        age_preds = self.age_client.infer_without_preprocess(preprocessed_frame)
        gender_preds = self.gender_client.infer_without_preprocess(preprocessed_frame)
        emotion_preds = self.emotion_client.infer_without_preprocess(preprocessed_frame)
        
        # Get the index of maximum value and map to class names
        age_idx = np.argmax(age_preds)
        gender_idx = np.argmax(gender_preds)
        emotion_idx = np.argmax(emotion_preds)

        # Map indices to class names
        age_class = self.class_list['age'][age_idx]
        gender_class = self.class_list['gender'][gender_idx]
        emotion_class = self.class_list['emotion'][emotion_idx]

        # Return classification results
        return {
            'age': {
                "cls": age_class,
                "prob": float(np.max(age_preds))
            },
            'gender': {
                "cls": gender_class,
                "prob": float(np.max(gender_preds))
            },
            'emotion': {
                "cls": emotion_class,
                "prob": float(np.max(emotion_preds))
            }
        }
        
    def classify_from_detections(self, frame, face_detections):
        """
        Classify age, gender, and emotion for detected faces.
        
        Args:
            frame (numpy.ndarray): Input image in BGR format
            face_detections (list): List of face detection dictionaries, each containing:
                - 'xyxy': tuple of (x1, y1, x2, y2) bounding box coordinates
                - 'conf': confidence score
                - 'facepoint': face landmarks (optional)
                - 'feature': face features (optional)
        
        Returns:
            list: Enhanced face detections with added classification results.
                Each detection now includes:
                - All original keys (xyxy, conf, facepoint, feature, etc.)
                - 'age': {'cls': str, 'prob': float}
                - 'gender': {'cls': str, 'prob': float} 
                - 'emotion': {'cls': str, 'prob': float}
        
        Example:
            Input face_detections:
            [{'conf': 0.88, 'xyxy': (100, 50, 200, 150)}]
            
            Output:
            [{'conf': 0.88, 'xyxy': (100, 50, 200, 150),
              'age': {'cls': 'Adult', 'prob': 0.85},
              'gender': {'cls': 'Male', 'prob': 0.92},
              'emotion': {'cls': 'Happy', 'prob': 0.78}}]
        """
        results = []
        
        for face_detection in face_detections:
            # Extract face region using bounding box coordinates
            x1, y1, x2, y2 = face_detection['xyxy']
            face_crop = frame[y1:y2, x1:x2]
            
            # Preprocess the cropped face
            preprocessed_frame = self.age_client._preprocess(face_crop)
            
            age_preds = self.age_client.infer_without_preprocess(preprocessed_frame)
            gender_preds = self.gender_client.infer_without_preprocess(preprocessed_frame)
            emotion_preds = self.emotion_client.infer_without_preprocess(preprocessed_frame)
            # format array([[A, B, C, ...]])

            # Get the index of maximum value and map to class names
            age_idx = np.argmax(age_preds)
            gender_idx = np.argmax(gender_preds)
            emotion_idx = np.argmax(emotion_preds)

            # Map indices to class names
            age_class = self.class_list['age'][age_idx]
            gender_class = self.class_list['gender'][gender_idx]
            emotion_class = self.class_list['emotion'][emotion_idx]

            # Copy the original face detection and add age/gender/emotion
            face_result = face_detection.copy()
            face_result['age'] = {
                "cls": age_class,
                "prob": float(np.max(age_preds))
            }
            face_result['gender'] = {
                "cls": gender_class,
                "prob": float(np.max(gender_preds))
            }
            face_result['emotion'] = {
                "cls": emotion_class,
                "prob": float(np.max(emotion_preds))
            }
            
            results.append(face_result)
        
        return results


if __name__ == "__main__":
    test_img = cv2.imread('test.png') 
    client = AgeGenderEmotionClient(server_url='localhost:8001')
    results = client.classify(test_img)
    print("Pred:", results)
   