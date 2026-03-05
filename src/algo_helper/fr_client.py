import os
import glob
import shutil
import cv2
import json
import numpy as np

from algo_helper.fd_client import FaceDetectionClient
from algo_helper._arcface_client import ArcFaceClient

class FaceRecognitionClient:
    def __init__(self, server_url='localhost:8001'):
        self.face_detection_client = FaceDetectionClient(server_url=server_url)
        self.arcface_client = ArcFaceClient(server_url=server_url)
        self.arr_features = None
        self.database_fr_names = None
        self.user_name_list = None

    # ==========================
    # Step 2: Create a feature database from image folders
    # ==========================
    def create_database(
        self, 
        images_folder_path="./database_fr", 
        output_prefix="_k_arcface_ires100.npy", 
        output_path="./database_fr_registered"  # fixed name
    ):
        # Step 2a: Remove folder if it exists to start fresh
        if os.path.exists(output_path):
            print(f"Folder '{output_path}' exists. Deleting it to start fresh...")
            shutil.rmtree(output_path)
        os.makedirs(output_path, exist_ok=True)
        print(f"Output folder created at: {output_path}")

        # Step 2b: Load images with supported extensions
        image_paths = []
        extensions = ["jpg", "png", "jpeg", "heic"]
        for ext in extensions:
            for e in [ext.lower(), ext.upper()]:
                pattern = os.path.join(images_folder_path, "*", f"*.{e}")
                image_paths.extend(glob.glob(pattern))

        # Step 2c: Process each image
        for img_path in image_paths:
            print(f"Processing {img_path}")
            frame = cv2.imread(img_path)
            if frame is None:
                print(f"Could not read image: {img_path}")
                continue

            try:
                print(f"Image shape: {frame.shape}")
            except Exception as e:
                print(f"Image shape error for {img_path}: {e}")
                continue

            # Step 2d: Detect faces and extract features
            detections = self.face_detection_client.detect_faces(frame)
            results = self.arcface_client.extract_feature_from_detections(frame, detections)
            if len(results) == 0:
                print(f"No face detected in {img_path}")
                continue

            # Step 2e: Create subfolder for the person's base name
            base_folder_name = os.path.basename(os.path.dirname(img_path))
            subfolder_path = os.path.join(output_path, base_folder_name)
            os.makedirs(subfolder_path, exist_ok=True)

            # Step 2f: Save extracted feature to .npy file
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            npy_path_out = os.path.join(subfolder_path, base_name + output_prefix)
            # np.save(npy_path_out, results[0]["feature"])
            feature = results[0]["feature"]

            # Remove batch dimension if exists
            feature = np.array(feature).squeeze()

            # Ensure correct shape (512,)
            if feature.shape != (512,):
                print(f"⚠️ Unexpected feature shape {feature.shape} for {img_path}")
                continue

            np.save(npy_path_out, feature)
            print(f"Saved feature to {npy_path_out}")

    # ==========================
    # Step 3: Load an existing feature database
    # ==========================
    def load_database(self, folder_path, output_prefix="_k_arcface_ires100.npy"):
        arr_features = []
        database_fr_names = {}
        user_name_list = set()
        feature_idx_count = 0 

        print("LOAD FR DATABASE")
        user_dirs = glob.glob(os.path.join(folder_path, "*"))
        for user_dir in user_dirs:
            user_name = os.path.basename(user_dir)
            print("Name: ", user_name)

            # Load all feature files in the directory
            feature_paths = glob.glob(os.path.join(user_dir, f"*{output_prefix}"))
            for f_path in feature_paths: 
                print("Load feature: ", f_path)
                feature = np.load(f_path)

                # Store in arrays
                arr_features.append(feature)
                database_fr_names[feature_idx_count] = {"name": user_name}
                feature_idx_count += 1
                user_name_list.add(user_name)

                assert len(arr_features) == feature_idx_count, (
                    f"Mismatch: len(arr_features)={len(arr_features)} vs feature_idx_count={feature_idx_count}"
                )

        # self.arr_features = np.array(arr_features).squeeze(1)
        if len(arr_features) == 0:
            print("❌ No feature embeddings found in database folder")
            self.arr_features = np.array([])
            return

        self.arr_features = np.array(arr_features)

        self.database_fr_names = database_fr_names
        self.user_name_list = user_name_list

        print("Loaded Database FR: ", len(user_dirs))
        print("Name list: ", user_name_list)

    # ==========================
    # Step 4: Identify a person from a feature vector
    # ==========================
    def _get_name(self,features, thres=0.25, metadata_folder=None):
        conf = 0
        name = "Unknown"
        age = "TBD"
        gender = "TBD"

        # Step 4a: Check if the database is loaded
        if self.arr_features is None or len(self.arr_features) == 0:
            print("No database loaded.")
            return name

        # Step 4b: Normalize feature vector
        feature = np.array([features]).reshape(1, 512)
        # print("feature shape:", feature.shape)
        # print("database shape:", self.arr_features.shape)
        # Step 4c: Compute cosine similarity with database
        similar = np.einsum('ij,kj->ik', feature, self.arr_features)
        max_score = np.amax(similar, axis=1)
        conf = max_score[0]

        # Step 4d: Check threshold and retrieve metadata
        if max_score > thres:
            max_ind = np.where(similar == max_score[:, None])[1][0]
            personAtt = self.database_fr_names[max_ind]
            name = personAtt['name']
            conf = max_score[0]
            # print(name, conf)

            ## ONLY IF EXIST
            if metadata_folder: 
                attr_path = os.path.join(metadata_folder, name, "attr.json")
                if os.path.exists(attr_path):
                    with open(attr_path) as f:
                        data = json.load(f)
                        name = data.get('name', name)
                        gender = data.get('gender', 'TBD')
                        age = data.get('age', 'TBD')  

        # Step 4e: Return results
        return conf, name, gender, age

    
    def recognize_face(self, face_crop, thres=0.25):
        _arc_feature = self.arcface_client.extract_feature(face_crop)
        fr_conf, fr_name, face_gender, face_age = self._get_name(_arc_feature, thres=thres)
        return fr_conf, fr_name, face_gender, face_age 

       

# ==========================
# Example main to create the database
# ==========================
if __name__ == "__main__":
    fr_client = FaceRecognitionClient()
    fr_client.create_database(images_folder_path="./database_fr")  # Will create fresh database_fr_registered
