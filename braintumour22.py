1.py ( main code)
# Brain Tumor Detection using Fine-tuned EfficientNet-B0
# Dataset: Brain Tumor MRI Dataset (4 classes: glioma, meningioma, notumor, pituitary)

# Importing TensorFlow library
import tensorflow as tensorflow_library
# Importing ImageDataGenerator from Keras for data preprocessing and augmentation
ImageDataGenerator_class = tensorflow_library.keras.preprocessing.image.ImageDataGenerator
# Importing EfficientNetB0 model from Keras applications for transfer learning
EfficientNetB0_model = tensorflow_library.keras.applications.efficientnet.EfficientNetB0
# Importing layers module from Keras for adding layers to the model
layers_module = tensorflow_library.keras.layers
# Importing models module from Keras for creating and managing the model
models_module = tensorflow_library.keras.models
# Importing optimizers module from Keras for optimization algorithms
optimizers_module = tensorflow_library.keras.optimizers
# Importing callbacks module from Keras for training callbacks
callbacks_module = tensorflow_library.keras.callbacks

# Other necessary imports
import numpy as numpy_library
import pandas as pandas_library
import matplotlib.pyplot as pyplot_library
import seaborn as seaborn_library
import cv2 as cv2_library
import os as os_library
from pathlib import Path as Path_class
from sklearn.metrics import confusion_matrix as confusion_matrix_function
from sklearn.metrics import classification_report as classification_report_function
from sklearn.metrics import roc_auc_score as roc_auc_score_function
from sklearn.metrics import roc_curve as roc_curve_function
from sklearn.preprocessing import LabelBinarizer as LabelBinarizer_class
import warnings as warnings_library
warnings_library.filterwarnings('ignore')

# Set random seeds for reproducibility
numpy_library.random.seed(42)
tensorflow_library.random.set_seed(42)

class BrainTumorDetector:
    def __init__(self, data_path, img_size=224, batch_size=32, classification_type='multiclass'):
        """
        Initialize Brain Tumor Detector
        
        Args:
            data_path: Path to dataset folder containing Training and Testing folders
            img_size: Input image size (default: 224 for EfficientNet)
            batch_size: Batch size for training
            classification_type: 'multiclass' (4 classes) or 'binary' (tumor vs no tumor)
        """
        self.data_path = Path_class(data_path)
        self.img_size = img_size
        self.batch_size = batch_size
        self.classification_type = classification_type
        self.model = None
        self.history = None
        
        # Define class names
        self.class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
        
        if classification_type == 'binary':
            self.num_classes = 2
            self.final_activation = 'sigmoid'
            self.loss_function = 'binary_crossentropy'
        else:
            self.num_classes = 4
            self.final_activation = 'softmax'
            self.loss_function = 'categorical_crossentropy'
            
    def preprocess_image(self, image_path):
        """
        Apply preprocessing steps as described in the paper:
        1. Convert to grayscale then back to RGB
        2. Apply Gaussian blur
        3. Apply high-pass filter for sharpening
        4. Normalize pixel values
        """
        try:
            # Read image
            img = cv2_library.imread(str(image_path))
            if img is None:
                return None
                
            # Convert BGR to RGB
            img = cv2_library.cvtColor(img, cv2_library.COLOR_BGR2RGB)
            
            # Resize to target size
            img = cv2_library.resize(img, (self.img_size, self.img_size))
            
            # Convert to grayscale for preprocessing
            gray = cv2_library.cvtColor(img, cv2_library.COLOR_RGB2GRAY)
            
            # Apply Gaussian blur to reduce noise
            blurred = cv2_library.GaussianBlur(gray, (5, 5), 0)
            
            # Apply high-pass filter (sharpening)
            kernel = numpy_library.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
            sharpened = cv2_library.filter2D(blurred, -1, kernel)
            
            # Convert back to 3-channel for EfficientNet
            processed = cv2_library.cvtColor(sharpened, cv2_library.COLOR_GRAY2RGB)
            
            # Normalize to [0, 1]
            processed = processed.astype(numpy_library.float32) / 255.0
            
            return processed
            
        except Exception as e:
            print(f"Error preprocessing image {image_path}: {e}")
            return None
    
    def create_data_generators(self):
        """Create data generators with augmentation"""
        
        # Training data augmentation (as mentioned in paper)
        train_datagen = ImageDataGenerator_class(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.1,
            height_shift_range=0.1,
            horizontal_flip=True,
            vertical_flip=True,
            zoom_range=0.1,
            fill_mode='nearest'
        )
        
        # Validation data (no augmentation, only rescaling)
        test_datagen = ImageDataGenerator_class(rescale=1./255)
        
        # Training generator
        train_generator = train_datagen.flow_from_directory(
            self.data_path / 'Training',
            target_size=(self.img_size, self.img_size),
            batch_size=self.batch_size,
            class_mode='categorical' if self.classification_type == 'multiclass' else 'binary',
            shuffle=True,
            seed=42
        )
        
        # Testing generator
        test_generator = test_datagen.flow_from_directory(
            self.data_path / 'Testing',
            target_size=(self.img_size, self.img_size),
            batch_size=self.batch_size,
            class_mode='categorical' if self.classification_type == 'multiclass' else 'binary',
            shuffle=False,
            seed=42
        )
        
        return train_generator, test_generator
    
    def build_model(self):
        """Build fine-tuned EfficientNet-B0 model as described in the paper"""
        
        # Load pre-trained EfficientNet-B0
        base_model = EfficientNetB0_model(
            weights='imagenet',
            include_top=False,
            input_shape=(self.img_size, self.img_size, 3)
        )
        
        # Freeze base model layers initially
        base_model.trainable = False
        
        # Build model with proposed layers from the paper
        model = models_module.Sequential([
            base_model,
            layers_module.GlobalAveragePooling2D(),
            layers_module.Flatten(),
            layers_module.Dense(128, activation='relu'),
            layers_module.Dropout(0.2),
            layers_module.Dense(self.num_classes, activation=self.final_activation)
        ])
        
        # Compile model with Adam optimizer as mentioned in paper
        model.compile(
            optimizer=optimizers_module.Adam(learning_rate=1e-3),
            loss=self.loss_function,
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def train_model(self, epochs=50, fine_tune_epochs=30):
        """
        Train the model in two phases as described in the paper:
        1. Train only the top layers
        2. Fine-tune the entire network
        """
        
        # Create data generators
        train_gen, test_gen = self.create_data_generators()
        
        # Callbacks
        callbacks = [
            callbacks_module.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            callbacks_module.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            callbacks_module.ModelCheckpoint(
                'best_brain_tumor_model.keras',
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        print("Phase 1: Training top layers only...")
        
        # Phase 1: Train only the classifier
        history1 = self.model.fit(
            train_gen,
            epochs=epochs,
            validation_data=test_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        print("\nPhase 2: Fine-tuning entire network...")
        
        # Phase 2: Unfreeze and fine-tune
        self.model.layers[0].trainable = True
        
        # Use a lower learning rate for fine-tuning
        self.model.compile(
            optimizer=optimizers_module.Adam(learning_rate=1e-5),
            loss=self.loss_function,
            metrics=['accuracy']
        )
        
        history2 = self.model.fit(
            train_gen,
            epochs=fine_tune_epochs,
            validation_data=test_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        # Combine histories
        self.history = {
            'accuracy': history1.history['accuracy'] + history2.history['accuracy'],
            'val_accuracy': history1.history['val_accuracy'] + history2.history['val_accuracy'],
            'loss': history1.history['loss'] + history2.history['loss'],
            'val_loss': history1.history['val_loss'] + history2.history['val_loss']
        }
        
        return self.history
    
    def plot_training_history(self):
        """Plot training and validation metrics"""
        if self.history is None:
            print("No training history found. Train the model first.")
            return
            
        fig, (ax1, ax2) = pyplot_library.subplots(1, 2, figsize=(15, 5))
        # Accuracy plot
        ax1.plot(self.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Loss plot
        ax2.plot(self.history['loss'], label='Training Loss')
        ax2.plot(self.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        pyplot_library.tight_layout()
        pyplot_library.show()
    
    def evaluate_model(self):
        """Evaluate model and generate comprehensive metrics"""
        
        # Create test generator
        _, test_gen = self.create_data_generators()
        
        # Get predictions
        predictions = self.model.predict(test_gen)
        
        if self.classification_type == 'binary':
            y_pred = (predictions > 0.5).astype(int)
            y_true = test_gen.classes
        else:
            y_pred = numpy_library.argmax(predictions, axis=1)
            y_true = test_gen.classes
        
        # Calculate metrics
        accuracy = numpy_library.mean(y_pred.flatten() == y_true)
        
        print(f"Test Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        
        if self.classification_type == 'binary':
            target_names = ['No Tumor', 'Tumor']
        else:
            target_names = self.class_names
            
        print(classification_report_function(y_true, y_pred, target_names=target_names))
        
        # Confusion Matrix
        cm = confusion_matrix_function(y_true, y_pred)
        
        pyplot_library.figure(figsize=(8, 6))
        seaborn_library.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=target_names, yticklabels=target_names)
        pyplot_library.title('Confusion Matrix')
        pyplot_library.ylabel('True Label')
        pyplot_library.xlabel('Predicted Label')
        pyplot_library.show()
        
        # ROC Curve for binary classification
        if self.classification_type == 'binary':
            fpr, tpr, _ = roc_curve_function(y_true, predictions)
            auc_score = roc_auc_score_function(y_true, predictions)
            
            pyplot_library.figure(figsize=(6, 6))
            pyplot_library.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc_score:.3f})')
            pyplot_library.plot([0, 1], [0, 1], 'k--')
            pyplot_library.xlabel('False Positive Rate')
            pyplot_library.ylabel('True Positive Rate')
            pyplot_library.title('ROC Curve')
            pyplot_library.legend()
            pyplot_library.grid(True)
            pyplot_library.show()
            
            print(f"AUC Score: {auc_score:.4f}")
        
        return accuracy, cm
    
    def predict_single_image(self, image_path):
        """Predict single image"""
        if self.model is None:
            print("Model not trained yet!")
            return None
            
        # Preprocess image
        img = cv2_library.imread(str(image_path))
        img = cv2_library.cvtColor(img, cv2_library.COLOR_BGR2RGB)
        img = cv2_library.resize(img, (self.img_size, self.img_size))
        img = img.astype(numpy_library.float32) / 255.0
        img = numpy_library.expand_dims(img, axis=0)
        
        # Make prediction
        prediction = self.model.predict(img)
        
        if self.classification_type == 'binary':
            prob = prediction[0][0]
            pred_class = "Tumor" if prob > 0.5 else "No Tumor"
            confidence = prob if prob > 0.5 else 1 - prob
        else:
            pred_idx = numpy_library.argmax(prediction)
            pred_class = self.class_names[pred_idx]
            confidence = prediction[0][pred_idx]
        
        return pred_class, confidence

# Usage Example
def main():
    # Initialize detector
    # For multiclass classification (4 classes)
    detector = BrainTumorDetector(
        data_path="Dataset",  # Update this path
        classification_type='multiclass'
    )
    
    # For binary classification (tumor vs no tumor)
    # detector = BrainTumorDetector(
    #     data_path="path/to/your/dataset",
    #     classification_type='binary'
    # )
    
    # Build model
    model = detector.build_model()
    print("Model built successfully!")
    print(f"Model summary:")
    model.summary()
    
    # Train model
    print("\nStarting training...")
    history = detector.train_model(epochs=50, fine_tune_epochs=30)
    
    # Plot training history
    detector.plot_training_history()
    
    # Evaluate model
    print("\nEvaluating model...")
    accuracy, cm = detector.evaluate_model()
    
    #Example prediction
    pred_class, confidence = detector.predict_single_image("2.jpg")
    print(f"Prediction: {pred_class} (Confidence: {confidence:.4f})")

if __name__ == "__main__":
    main()





brain_tumor_detector.py (Ui)
# brain_tumor_ui.py
# Separate UI application to load saved model and test images

import tensorflow as tf
import numpy as np
import cv2
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import json
import os
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class BrainTumorUI:
    def __init__(self):
        self.model = None
        self.img_size = 224
        self.class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']
        self.classification_type = 'multiclass'
        self.setup_ui()
        
    def setup_ui(self):
        """Setup the user interface"""
        self.root = tk.Tk()
        self.root.title("Brain Tumor Detection - Image Tester")
        self.root.geometry("900x700")
        self.root.configure(bg='#f0f8ff')
        
        # Main title
        title_label = tk.Label(self.root, text="🧠 Brain Tumor Detection System", 
                              font=("Arial", 24, "bold"), bg='#f0f8ff', fg='#2c3e50')
        title_label.pack(pady=20)
        
        # Model status frame
        status_frame = tk.Frame(self.root, bg='#f0f8ff')
        status_frame.pack(pady=15)
        
        tk.Label(status_frame, text="Model Status:", font=("Arial", 12, "bold"), 
                bg='#f0f8ff', fg='#34495e').pack()
        
        self.status_label = tk.Label(status_frame, text="❌ Not Loaded", 
                                    font=("Arial", 12), bg='#f0f8ff', fg='#e74c3c')
        self.status_label.pack(pady=5)
        
        # Load model button
        load_button = tk.Button(status_frame, text="🔄 Load Trained Model", 
                               command=self.load_model, font=("Arial", 11, "bold"),
                               bg='#3498db', fg='white', padx=20, pady=8,
                               relief='raised', borderwidth=2)
        load_button.pack(pady=10)
        
        # Separator
        separator1 = ttk.Separator(self.root, orient='horizontal')
        separator1.pack(fill='x', padx=50, pady=20)
        
        # Image selection frame
        select_frame = tk.Frame(self.root, bg='#f0f8ff')
        select_frame.pack(pady=15)
        
        tk.Label(select_frame, text="📁 Select MRI Image for Analysis", 
                font=("Arial", 14, "bold"), bg='#f0f8ff', fg='#34495e').pack()
        
        self.select_button = tk.Button(select_frame, text="Choose Image", 
                                      command=self.select_image, state='disabled',
                                      font=("Arial", 11), bg='#27ae60', fg='white',
                                      padx=20, pady=8, relief='raised', borderwidth=2)
        self.select_button.pack(pady=10)
        
        # Image display frame
        self.image_frame = tk.Frame(self.root, bg='#f0f8ff')
        self.image_frame.pack(pady=20)
        
        self.image_label = tk.Label(self.image_frame, text="No image selected\n\n📷", 
                                   bg='white', fg='#7f8c8d', width=40, height=15,
                                   font=("Arial", 12), relief='sunken', borderwidth=2)
        self.image_label.pack()
        
        # Predict button
        self.predict_button = tk.Button(self.image_frame, text="🔍 Analyze Image", 
                                       command=self.predict_image, state='disabled',
                                       font=("Arial", 12, "bold"), bg='#e67e22', fg='white',
                                       padx=30, pady=10, relief='raised', borderwidth=2)
        self.predict_button.pack(pady=15)
        
        # Results frame
        results_frame = tk.Frame(self.root, bg='#ecf0f1', relief='ridge', borderwidth=2)
        results_frame.pack(pady=20, padx=40, fill='x')
        
        tk.Label(results_frame, text="📊 Analysis Results", 
                font=("Arial", 14, "bold"), bg='#ecf0f1', fg='#2c3e50').pack(pady=10)
        
        self.result_label = tk.Label(results_frame, text="", 
                                    font=("Arial", 16, "bold"), bg='#ecf0f1')
        self.result_label.pack(pady=5)
        
        self.confidence_label = tk.Label(results_frame, text="", 
                                        font=("Arial", 12), bg='#ecf0f1', fg='#7f8c8d')
        self.confidence_label.pack(pady=(0, 10))
        
        # Instructions
        instructions = tk.Label(self.root, 
                               text="Instructions: 1) Load the trained model  2) Select an MRI image  3) Click Analyze",
                               font=("Arial", 10), bg='#f0f8ff', fg='#7f8c8d')
        instructions.pack(side='bottom', pady=10)
        
    def load_model(self):
        """Load the trained model"""
        try:
            # Check if model files exist
            model_path = 'best_brain_tumor_model.keras'
            config_path = 'model_config.json'
            
            if not os.path.exists(model_path):
                messagebox.showerror("Error", 
                    f"Model file '{model_path}' not found!\n\nPlease make sure you have:\n"
                    "1. Trained the model first\n"
                    "2. The model file is in the same directory as this script")
                return
            
            # Load model
            self.model = tf.keras.models.load_model(model_path)
            
            # Load configuration if exists
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    config = json.load(f)
                    self.img_size = config.get('img_size', 224)
                    self.class_names = config.get('class_names', ['glioma', 'meningioma', 'notumor', 'pituitary'])
                    self.classification_type = config.get('classification_type', 'multiclass')
            
            # Update UI
            self.status_label.config(text="✅ Model Loaded Successfully", fg='#27ae60')
            self.select_button.config(state='normal')
            
            messagebox.showinfo("Success", 
                f"Model loaded successfully!\n\n"
                f"Type: {self.classification_type}\n"
                f"Classes: {', '.join(self.class_names)}")
                
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model:\n{str(e)}")
    
    def select_image(self):
        """Select an image file for testing"""
        file_path = filedialog.askopenfilename(
            title="Select MRI Image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.gif"),
                ("JPEG files", "*.jpg *.jpeg"),
                ("PNG files", "*.png"),
                ("All files", "*.*")
            ]
        )
        
        if file_path:
            self.selected_image_path = file_path
            self.display_image(file_path)
            self.predict_button.config(state='normal')
            self.result_label.config(text="")
            self.confidence_label.config(text="")
    
    def display_image(self, image_path):
        """Display the selected image"""
        try:
            # Open and resize image for display
            img = Image.open(image_path)
            img.thumbnail((350, 350), Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(img)
            
            # Update label
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo  # Keep a reference
            
            # Show image path
            filename = os.path.basename(image_path)
            self.image_label.config(text=f"Selected: {filename}")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image:\n{str(e)}")
    
    def preprocess_image(self, image_path):
        """Preprocess image for prediction (same as training)"""
        try:
            # Read image
            img = cv2.imread(str(image_path))
            if img is None:
                return None
                
            # Convert BGR to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize to target size
            img = cv2.resize(img, (self.img_size, self.img_size))
            
            # Normalize to [0, 1]
            img = img.astype(np.float32) / 255.0
            
            # Add batch dimension
            img = np.expand_dims(img, axis=0)
            
            return img
            
        except Exception as e:
            print(f"Error preprocessing image: {e}")
            return None
    
    def predict_image(self):
        """Predict the selected image"""
        try:
            if not hasattr(self, 'selected_image_path'):
                messagebox.showerror("Error", "No image selected!")
                return
                
            if self.model is None:
                messagebox.showerror("Error", "No model loaded!")
                return
            
            # Preprocess image
            processed_img = self.preprocess_image(self.selected_image_path)
            if processed_img is None:
                messagebox.showerror("Error", "Failed to preprocess image!")
                return
            
            # Make prediction
            prediction = self.model.predict(processed_img, verbose=0)
            
            if self.classification_type == 'binary':
                prob = prediction[0][0]
                pred_class = "Tumor" if prob > 0.5 else "No Tumor"
                confidence = prob if prob > 0.5 else 1 - prob
            else:
                pred_idx = np.argmax(prediction)
                pred_class = self.class_names[pred_idx]
                confidence = prediction[0][pred_idx]
            
            # Display results with emojis and colors
            result_text = f"🎯 Prediction: {pred_class.upper()}"
            confidence_text = f"📈 Confidence: {confidence:.4f} ({confidence*100:.2f}%)"
            
            self.result_label.config(text=result_text)
            self.confidence_label.config(text=confidence_text)
            
            # Color code the result
            if pred_class.lower() in ['notumor', 'no tumor']:
                self.result_label.config(fg='#27ae60')  # Green for no tumor
                result_emoji = "✅ Good News!"
            else:
                self.result_label.config(fg='#e74c3c')  # Red for tumor detected
                result_emoji = "⚠️ Tumor Detected"
            
            # Show popup with result
            messagebox.showinfo("Analysis Complete", 
                f"{result_emoji}\n\n"
                f"Prediction: {pred_class}\n"
                f"Confidence: {confidence*100:.2f}%\n\n"
                f"Note: This is for educational purposes only.\n"
                f"Please consult a medical professional for proper diagnosis.")
                
        except Exception as e:
            messagebox.showerror("Error", f"Prediction failed:\n{str(e)}")
    
    def run(self):
        """Run the UI application"""
        print("🚀 Starting Brain Tumor Detection UI...")
        print("📁 Make sure 'best_brain_tumor_model.keras' is in the current directory")
        self.root.mainloop()

def main():
    """Main function to run the UI application"""
    print("="*60)
    print("🧠 BRAIN TUMOR DETECTION - UI APPLICATION")
    print("="*60)
    print()
    
    # Check if model exists
    if os.path.exists('best_brain_tumor_model.keras'):
        print("✅ Model file found!")
    else:
        print("❌ Model file 'best_brain_tumor_model.keras' not found!")
        print("   Please train the model first using the main training script.")
        print()
    
    if os.path.exists('model_config.json'):
        print("✅ Configuration file found!")
    else:
        print("⚠️  Configuration file not found, using defaults.")
    
    print()
    print("🎯 Starting UI application...")
    
    # Create and run UI
    app = BrainTumorUI()
    app.run()
if __name__ == "__main__":
    main()
