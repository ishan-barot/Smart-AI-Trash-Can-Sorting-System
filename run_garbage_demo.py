#!/usr/bin/env python3
"""
===============================================================================
AI GARBAGE SORTING - WEBCAM DEMO
===============================================================================

DESCRIPTION:
    Real-time garbage classification using a pre-trained deep learning model.
    This demo opens your webcam and classifies garbage items in real-time.

REQUIREMENTS:
    pip install tensorflow opencv-python numpy

USAGE:
    python3 run_garbage_demo.py

CONTROLS:
    - Press 'q' to quit the demo

SUPPORTED CLASSES:
    cardboard, glass, metal, paper, plastic, trash

===============================================================================
"""

import sys
import os
import cv2
import numpy as np
from tensorflow import keras

# Configuration
MODEL_PATH = 'garbage_sorting_model.h5'
CLASS_LABELS = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
IMG_SIZE = 224
CAMERA_INDEX = 0

# Color scheme for display (BGR format)
COLORS = {
    'bg': (40, 40, 40),
    'text': (255, 255, 255),
    'header': (100, 200, 255),
    'prediction': (0, 255, 0),
    'confidence': (255, 200, 0)
}


def load_model():
    """Load the pre-trained garbage sorting model."""
    try:
        if not os.path.exists(MODEL_PATH):
            print(f"❌ ERROR: Model file not found at '{MODEL_PATH}'")
            print(f"   Please ensure the model file is in the same directory as this script.")
            sys.exit(1)
        
        print(f"📦 Loading model from '{MODEL_PATH}'...")
        model = keras.models.load_model(MODEL_PATH)
        print(f"✅ Model loaded successfully!")
        return model
    
    except Exception as e:
        print(f"❌ ERROR: Failed to load model: {e}")
        sys.exit(1)


def preprocess_frame(frame):
    """Preprocess the webcam frame for model prediction."""
    # Resize to model input size
    resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    # Normalize pixel values to [0, 1]
    normalized = resized.astype('float32') / 255.0
    # Add batch dimension
    batch = np.expand_dims(normalized, axis=0)
    return batch


def draw_prediction_overlay(frame, prediction_class, confidence):
    """Draw prediction information on the frame."""
    height, width = frame.shape[:2]
    
    # Create semi-transparent overlay for better text visibility
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, 120), COLORS['bg'], -1)
    frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)
    
    # Draw header
    cv2.putText(frame, "AI Garbage Sorting Demo", (20, 35),
                cv2.FONT_HERSHEY_BOLD, 1.0, COLORS['header'], 2)
    
    # Draw prediction
    pred_text = f"Prediction: {prediction_class.upper()}"
    cv2.putText(frame, pred_text, (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS['prediction'], 2)
    
    # Draw confidence
    conf_text = f"Confidence: {confidence:.1f}%"
    cv2.putText(frame, conf_text, (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS['confidence'], 2)
    
    # Draw instructions at the bottom
    cv2.putText(frame, "Press 'q' to quit", (20, height - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS['text'], 1)
    
    return frame


def run_demo():
    """Main function to run the webcam demo."""
    print("\n" + "="*70)
    print("🎥 AI GARBAGE SORTING - WEBCAM DEMO")
    print("="*70)
    
    # Load the model
    model = load_model()
    
    # Initialize webcam
    print(f"📷 Opening webcam (camera index: {CAMERA_INDEX})...")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    
    if not cap.isOpened():
        print("❌ ERROR: Could not open webcam.")
        print("   Troubleshooting:")
        print("   - Check if your webcam is connected")
        print("   - Try changing CAMERA_INDEX in the script (0, 1, 2, etc.)")
        print("   - Check if another application is using the webcam")
        sys.exit(1)
    
    # Set webcam properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("✅ Webcam opened successfully!")
    print("\n📋 Instructions:")
    print("   - Hold garbage items in front of the camera")
    print("   - The AI will classify them in real-time")
    print("   - Press 'q' to quit the demo")
    print("\n🚀 Starting demo...\n")
    
    try:
        while True:
            # Capture frame
            ret, frame = cap.read()
            
            if not ret:
                print("⚠️  WARNING: Failed to capture frame from webcam")
                break
            
            # Make prediction
            processed_frame = preprocess_frame(frame)
            predictions = model.predict(processed_frame, verbose=0)
            
            # Get the class with highest probability
            predicted_class_idx = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class_idx] * 100
            predicted_class = CLASS_LABELS[predicted_class_idx]
            
            # Draw overlay with predictions
            display_frame = draw_prediction_overlay(frame, predicted_class, confidence)
            
            # Show the frame
            cv2.imshow('AI Garbage Sorting Demo', display_frame)
            
            # Check for quit command
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n👋 Exiting demo...")
                break
    
    except KeyboardInterrupt:
        print("\n\n⚠️  Demo interrupted by user (Ctrl+C)")
    
    except Exception as e:
        print(f"\n❌ ERROR during demo: {e}")
    
    finally:
        # Clean up
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Demo closed successfully!")
        print("="*70 + "\n")


if __name__ == "__main__":
    run_demo()
