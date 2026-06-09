import cv2
import numpy as np
import tensorflow as tf
import json
import time

# --- 1. Load Model and Labels ---
MODEL_PATH = 'isl_alphabet_model.h5'
LABELS_PATH = 'class_labels.json'

# Load the trained model
model = tf.keras.models.load_model(MODEL_PATH)

# Load the class labels (e.g., {0: 'a', 1: 'b', ...})
with open(LABELS_PATH, 'r') as f:
    class_labels = json.load(f)

# --- 2. Define Constants ---
# The (x, y) coordinates for the top-left and bottom-right corners
# of the Region of Interest (ROI) box.
ROI_TOP_LEFT = (10, 50)
ROI_BOTTOM_RIGHT = (310, 350) # 300x300 box

# The model expects 64x64 RGB images
MODEL_INPUT_SIZE = (64, 64)

# --- 3. Initialize Webcam ---
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# --- 4. Main Loop for Real-time Translation ---
current_prediction = ""
last_prediction_time = time.time()
PREDICTION_COOLDOWN = 1.0  # Seconds

while True:
    # Read a frame from the webcam
    ret, frame = cap.read()
    if not ret:
        break

    # Flip the frame horizontally (like a mirror)
    frame = cv2.flip(frame, 1)
    
    # Create a copy for processing
    processed_frame = frame.copy()

    # Draw the ROI box on the frame
    cv2.rectangle(frame, ROI_TOP_LEFT, ROI_BOTTOM_RIGHT, (0, 255, 0), 2)

    # --- 5. Pre-process the ROI for the Model ---
    
    # Extract the ROI from the frame
    roi = processed_frame[ROI_TOP_LEFT[1]:ROI_BOTTOM_RIGHT[1], 
                          ROI_TOP_LEFT[0]:ROI_BOTTOM_RIGHT[0]]

    try:
        # Resize the ROI to what the model expects (64x64)
        roi_resized = cv2.resize(roi, MODEL_INPUT_SIZE, interpolation=cv2.INTER_AREA)
        
        # Convert to RGB (already in BGR, which is fine for RGB-trained model)
        # Normalize the pixel values (like in training)
        roi_normalized = roi_resized / 255.0
        
        # Reshape for the model (batch_size, height, width, channels)
        roi_input = np.expand_dims(roi_normalized, axis=0)

        # --- 6. Make Prediction ---
        # Make a prediction
        prediction = model.predict(roi_input)
        
        # Get the class with the highest probability
        predicted_index = np.argmax(prediction[0])
        confidence = np.max(prediction[0])

        # Get the corresponding letter
        if confidence > 0.8: # Only show confident predictions
            predicted_letter = class_labels[str(predicted_index)].upper()
        else:
            predicted_letter = ""

        # --- 7. Display Results ---
        
        # Display the predicted letter
        cv2.putText(frame, 
                    predicted_letter, 
                    (ROI_TOP_LEFT[0], ROI_TOP_LEFT[1] - 10), # Position above the box
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1.0, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Display confidence
        cv2.putText(frame, 
                    f"Conf: {confidence:.2f}", 
                    (ROI_TOP_LEFT[0], ROI_BOTTOM_RIGHT[1] + 20), # Position below the box
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, (255, 255, 255), 1, cv2.LINE_AA)

    except Exception as e:
        # Show an error if resizing fails (e.g., if ROI is empty)
        print(e)

    # Show the final frame
    cv2.imshow('Sign Language Translator', frame)

    # --- 8. Quit ---
    # Press 'q' to quit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- 9. Clean Up ---
cap.release()
cv2.destroyAllWindows()