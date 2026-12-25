import cv2
import numpy as np
from typing import List, Dict, Optional
from deepface import DeepFace


def detect_faces(image_input: np.ndarray, align: bool = True) -> List[Dict]:
    try:
        if not isinstance(image_input, np.ndarray):
            raise ValueError("image_input must be a numpy array")

        face_objs = DeepFace.extract_faces(
            img_path=image_input,
            detector_backend="retinaface",
            enforce_detection=True,
            align=align
        )

        return face_objs
    except Exception as e:
        print(f"Detection error: {e}")
        return []


def generate_face_embedding(face_matrix: np.ndarray) -> Optional[np.ndarray]:
    try:
        if not isinstance(face_matrix, np.ndarray):
            raise ValueError("face_matrix must be a numpy array")

        # Preprocessing
        face_matrix = cv2.resize(face_matrix, (112, 112))  # Standardize size for ArcFace
        if len(face_matrix.shape) == 3 and face_matrix.shape[2] == 3:
            face_matrix = cv2.cvtColor(face_matrix, cv2.COLOR_BGR2RGB)  # Convert to RGB

        # Generate 512D embedding using ArcFace
        embeddings = DeepFace.represent(
            img_path=face_matrix,
            model_name="ArcFace",  # 512D embeddings
            detector_backend="retinaface",
            enforce_detection=False
        )

        if not embeddings:
            return None

        embedding = np.asarray(embeddings[0]["embedding"], dtype=np.float32)
        norm = np.linalg.norm(embedding)

        if norm == 0:
            return None

        embedding = embedding / norm

        return embedding
    except Exception as e:
        print(f"Embedding failed: {e}")
        return None
