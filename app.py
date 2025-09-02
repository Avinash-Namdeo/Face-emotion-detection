# 🎭 Enhanced Facial Emotion Detection App with Professional UI
import gradio as gr
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import os
import time

def load_model():
    """Load model with TensorFlow compatibility fixes"""
    model_path = 'emotion_model.h5'
    
    if not os.path.exists(model_path):
        print(f"❌ Model file not found at: {model_path}")
        return None
    
    try:
        print(f"📂 Loading model from: {model_path}")
        
        custom_objects = {
            'InputLayer': tf.keras.layers.InputLayer,
        }
        
        model = tf.keras.models.load_model(
            model_path, 
            compile=False,
            custom_objects=custom_objects
        )
        
        print("✅ Model loaded successfully!")
        return model
        
    except Exception as e1:
        print(f"⚠️ Method 1 failed: {e1}")
        
        try:
            print("🔄 Trying alternative loading method...")
            
            model = tf.keras.Sequential([
                tf.keras.layers.Conv2D(64, (3, 3), activation='relu', input_shape=(48, 48, 1)),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.MaxPooling2D(2, 2),
                tf.keras.layers.Dropout(0.25),
                
                tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.MaxPooling2D(2, 2),
                tf.keras.layers.Dropout(0.25),
                
                tf.keras.layers.Conv2D(256, (3, 3), activation='relu'),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.MaxPooling2D(2, 2),
                tf.keras.layers.Dropout(0.25),
                
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(512, activation='relu'),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.Dense(7, activation='softmax')
            ])
            
            try:
                model.load_weights(model_path)
                print("✅ Model weights loaded successfully!")
                return model
            except:
                print("⚠️ Could not load weights, using random initialization")
                return model
                
        except Exception as e2:
            print(f"❌ Method 2 also failed: {e2}")
            return None

# Emotion classes with emojis
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
emotion_emojis = {
    'angry': '😠',
    'disgust': '🤢', 
    'fear': '😨',
    'happy': '😊',
    'neutral': '😐',
    'sad': '😢',
    'surprise': '😲'
}

emotion_descriptions = {
    'angry': 'Anger - Strong feeling of displeasure',
    'disgust': 'Disgust - Feeling of strong disapproval', 
    'fear': 'Fear - Feeling of being afraid or worried',
    'happy': 'Happiness - Feeling of joy and contentment',
    'neutral': 'Neutral - No particular emotion expressed',
    'sad': 'Sadness - Feeling of sorrow or unhappiness',
    'surprise': 'Surprise - Feeling of being astonished'
}

# Cache the model
model_cache = None
def get_model():
    global model_cache
    if model_cache is None:
        model_cache = load_model()
    return model_cache

def preprocess_image(image):
    """Preprocess image for emotion detection"""
    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    image = cv2.resize(image, (48, 48))
    image = image.astype('float32') / 255.0
    image = image.reshape(1, 48, 48, 1)
    
    return image

def predict_emotion(image):
    """Predict emotion from image with detailed results"""
    try:
        model = get_model()
        if model is None:
            return "Model loading failed", 0.0, {}, "Please check model file", "⚠️"
        
        processed_image = preprocess_image(np.array(image))
        
        # Add small delay for better UX
        time.sleep(0.5)
        
        predictions = model.predict(processed_image, verbose=0)
        
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class]) * 100
        emotion = class_names[predicted_class]
        
        results = {}
        for i, class_name in enumerate(class_names):
            results[class_name] = float(predictions[0][i])
        
        # Get emoji and description
        emoji = emotion_emojis.get(emotion, '🤔')
        description = emotion_descriptions.get(emotion, 'Unknown emotion')
        
        return emotion, confidence, results, description, emoji
        
    except Exception as e:
        print(f"❌ Prediction error: {str(e)}")
        return f"Error: {str(e)}", 0.0, {}, "Prediction failed", "❌"

def format_prediction_result(emotion, confidence, description, emoji):
    """Format the prediction result with rich styling"""
    if "Error" in emotion or "failed" in emotion:
        return f"""
        <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #ff6b6b, #feca57); border-radius: 15px; color: white; font-family: 'Arial', sans-serif;">
            <h2 style="margin: 0; font-size: 24px;">⚠️ Detection Failed</h2>
            <p style="margin: 10px 0; font-size: 16px;">{emotion}</p>
        </div>
        """
    
    # Confidence color based on score
    if confidence >= 70:
        confidence_color = "#27ae60"  # Green
        confidence_text = "High Confidence"
    elif confidence >= 50:
        confidence_color = "#f39c12"  # Orange
        confidence_text = "Medium Confidence"
    else:
        confidence_color = "#e74c3c"  # Red
        confidence_text = "Low Confidence"
    
    return f"""
    <div style="text-align: center; padding: 30px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 20px; color: white; font-family: 'Arial', sans-serif; box-shadow: 0 8px 25px rgba(0,0,0,0.2);">
        <div style="font-size: 80px; margin-bottom: 15px;">{emoji}</div>
        <h1 style="margin: 0; font-size: 36px; font-weight: bold; text-transform: uppercase; letter-spacing: 2px;">{emotion}</h1>
        <p style="margin: 10px 0; font-size: 18px; opacity: 0.9;">{description}</p>
    </div>
    """

def predict_interface(image):
    """Enhanced prediction interface with single output"""
    if image is None:
        return """
        <div style="text-align: center; padding: 60px 20px; background: rgba(248, 250, 252, 0.95); border-radius: 15px; color: #2d3748; border: 1px solid rgba(45, 55, 72, 0.1);">
            <div style="font-size: 60px; margin-bottom: 20px;">🤖</div>
            <h3 style="margin: 0; color: #2d3748; font-weight: 600;">Ready to Analyze</h3>
            <p style="margin: 10px 0; opacity: 0.8; color: #4a5568;">Upload an image to get started</p>
        </div>
        """
    
    emotion, confidence, all_results, description, emoji = predict_emotion(image)
    
    # Format result - KEEP YOUR EXISTING BEAUTIFUL BACKGROUNDS
    result_html = format_prediction_result(emotion, confidence, description, emoji)
    
    # ONLY RETURN result_html (remove all_results)
    return result_html



def get_tips():
    """Return photography tips for better results"""
    return """
    ## 📸 Tips for Better Results:
    
    **Good Lighting**: Use natural light or bright indoor lighting
    
    **Clear Face**: Ensure the face is clearly visible and not blurry  
    
    **Front-facing**: Direct frontal view works best
    
    **Single Person**: Focus on one person at a time
    
    **Unobstructed**: Remove sunglasses, masks, or hair covering the face
    
    **Neutral Background**: Plain backgrounds work better than busy ones
    """

# COMPLETE CSS FIX - Forces all text to be visible
custom_css = """
/* AGGRESSIVE FIX - Override all text visibility issues */
.gradio-container {
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif !important;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
}

/* FORCE ALL CONTAINERS TO HAVE WHITE BACKGROUND AND DARK TEXT */
.gradio-container .gr-form, 
.gradio-container .gr-box,
.gradio-container .gr-panel,
.gradio-container .gr-column,
.gradio-container .gr-row,
.image-container,
.output-container,
.tips-section,
.gradio-container .markdown,
.gradio-container .gr-markdown {
    background: white !important;
    color: #000000 !important;
    border-radius: 15px !important;
    padding: 20px !important;
    margin: 10px 0 !important;
    box-shadow: 0 4px 15px rgba(0,0,0,0.1) !important;
}

/* FORCE ALL TEXT ELEMENTS TO BE BLACK */
.gradio-container *:not(.main-header):not(.footer-section):not(.main-header *):not(.footer-section *) {
    color: #000000 !important;
}

/* SPECIFIC FIXES FOR DIFFERENT TEXT ELEMENTS */
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container h4,
.gradio-container p,
.gradio-container span,
.gradio-container div,
.gradio-container label,
.gradio-container li,
.gradio-container ul,
.gradio-container ol {
    color: #000000 !important;
    font-weight: 500 !important;
}

/* TIPS SECTION SPECIFIC FIX */
.tips-section,
.tips-section *,
.tips-section h1,
.tips-section h2,
.tips-section h3,
.tips-section p,
.tips-section li,
.tips-section span,
.tips-section div {
    background: white !important;
    color: #000000 !important;
    font-weight: 500 !important;
    line-height: 1.6 !important;
}

/* MARKDOWN CONTENT FIXES */
.gradio-container .gr-markdown,
.gradio-container .gr-markdown *,
.gradio-container .markdown,
.gradio-container .markdown * {
    background: white !important;
    color: #000000 !important;
    padding: 15px !important;
    border-radius: 10px !important;
}

/* FORM ELEMENTS */
.gradio-container .gr-form label,
.gradio-container .gr-box label,
.gradio-container label {
    color: #000000 !important;
    font-weight: bold !important;
    font-size: 16px !important;
    margin-bottom: 8px !important;
    display: block !important;
}

/* INPUT FIELDS */
.gradio-container input,
.gradio-container textarea,
.gradio-container select {
    background: white !important;
    color: #000000 !important;
    border: 2px solid #ccc !important;
    border-radius: 8px !important;
    padding: 10px !important;
}

/* BUTTON STYLING - Keep existing colors */
.btn-primary {
    background: linear-gradient(135deg, #ff6b6b, #feca57) !important;
    border: none !important;
    padding: 15px 30px !important;
    font-size: 18px !important;
    font-weight: bold !important;
    color: white !important;
    border-radius: 25px !important;
    box-shadow: 0 4px 15px rgba(0,0,0,0.2) !important;
    transition: all 0.3s ease !important;
}
.btn-primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(0,0,0,0.3) !important;
}

/* CLEAR BUTTON */
.gradio-container .gr-button:not(.btn-primary) {
    background: #6c757d !important;
    color: white !important;
    border: none !important;
    border-radius: 25px !important;
    padding: 15px 30px !important;
    font-weight: bold !important;
}

/* HEADER - KEEP WHITE TEXT */
.main-header,
.main-header * {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
    text-align: center !important;
    padding: 30px !important;
    border-radius: 20px !important;
    margin-bottom: 30px !important;
}

/* FOOTER - KEEP WHITE TEXT */
.footer-section,
.footer-section * {
    background: rgba(255, 255, 255, 0.15) !important;
    color: white !important;
    text-align: center !important;
    padding: 20px !important;
    border-radius: 15px !important;
    margin-top: 30px !important;
    backdrop-filter: blur(10px) !important;
}

/* EXAMPLES SECTION */
.gradio-container .gr-examples,
.gradio-container .gr-examples * {
    background: white !important;
    color: #000000 !important;
    border-radius: 10px !important;
    padding: 15px !important;
}

/* ACCORDION SECTIONS */
.gradio-container .gr-accordion,
.gradio-container .gr-accordion * {
    background: white !important;
    color: #000000 !important;
    border-radius: 10px !important;
    padding: 15px !important;
}

/* CONFIDENCE PLOT */
.gradio-container .gr-label,
.gradio-container .gr-label * {
    background: white !important;
    color: #000000 !important;
    border-radius: 10px !important;
}

/* IMAGE UPLOAD AREA */
.gradio-container .gr-image,
.gradio-container .gr-image * {
    background: white !important;
    color: #000000 !important;
    border: 2px dashed #ccc !important;
    border-radius: 10px !important;
    padding: 15px !important;
}

/* OVERRIDE ANY INHERITED STYLES */
.gradio-container .gr-column .gr-form,
.gradio-container .gr-column .gr-box,
.gradio-container .gr-row .gr-form,
.gradio-container .gr-row .gr-box {
    background: white !important;
}

/* ENSURE TEXT IS NEVER WHITE IN WHITE CONTAINERS */
.gradio-container .gr-column .gr-form *,
.gradio-container .gr-column .gr-box *,
.gradio-container .gr-row .gr-form *,
.gradio-container .gr-row .gr-box * {
    color: #000000 !important;
    text-shadow: none !important;
}
/* NUCLEAR FIX for Upload Card Header Strip */
.gradio-container .gr-image,
.gradio-container .gr-image *,
.gradio-container .gr-image > *,
.gradio-container .gr-image header,
.gradio-container .gr-image .header,
.gradio-container .gr-image .gr-block-label,
.gradio-container .gr-image .gr-label,
.gradio-container .gr-image .label-wrap,
.gradio-container .gr-image .gr-label-wrap,
.gradio-container .gr-image [class*="label"],
.gradio-container .gr-image [class*="header"],
.gradio-container .gr-image [class*="block"] {
    background: rgba(255, 255, 255, 0.95) !important;
    background-color: rgba(255, 255, 255, 0.95) !important;
    color: #1a202c !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* Target specific Gradio image component classes */
.image-container .gr-image,
.image-container .gr-image *,
.image-container *,
.image-container header,
.image-container .header,
.image-container [class*="svelte"] {
    background: rgba(255, 255, 255, 0.95) !important;
    background-color: rgba(255, 255, 255, 0.95) !important;
    color: #1a202c !important;
}

/* Override any remaining dark backgrounds */
.gradio-container [data-testid*="image"] *,
.gradio-container [data-testid*="upload"] *,
.gradio-container [class*="image"] *,
.gradio-container [class*="upload"] * {
    background: rgba(255, 255, 255, 0.95) !important;
    color: #1a202c !important;
}

/* Force white background on ALL nested elements */
.image-container * * *,
.image-container * * * *,
.image-container * * * * * {
    background: rgba(255, 255, 255, 0.95) !important;
    background-color: rgba(255, 255, 255, 0.95) !important;
    color: #1a202c !important;
}
"""




# Create the enhanced interface
with gr.Blocks(
    title="🎭 Emotion AI", 
    theme=gr.themes.Soft(),
    css=custom_css
) as demo:
    
    # Enhanced Header Section with Perfect Text Visibility
    gr.HTML("""
    <div style="
        background: linear-gradient(135deg, #667eea 0%, #764ba2 50%, #667eea 100%);
        position: relative;
        overflow: hidden;
        border-radius: 25px;
        margin: 20px 0 40px 0;
        box-shadow: 0 15px 35px rgba(102, 126, 234, 0.4), 0 5px 15px rgba(0, 0, 0, 0.1);
    ">
        <!-- Animated Background Elements -->
        <div style="
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: radial-gradient(circle, rgba(255,255,255,0.1) 1px, transparent 1px);
            background-size: 50px 50px;
            animation: float 20s linear infinite;
            opacity: 0.3;
        "></div>
        
        <div style="
            position: relative;
            z-index: 2;
            padding: 50px 30px;
            text-align: center;
        ">
            <!-- Main Title -->
            <div style="
                font-size: clamp(36px, 5vw, 56px);
                font-weight: 900;
                margin: 0 0 20px 0;
                background: linear-gradient(45deg, #ffffff, #f0f8ff, #ffffff);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                text-shadow: 0 4px 8px rgba(0,0,0,0.3);
                letter-spacing: -1px;
                line-height: 1.1;
            ">
                Emotion AI
            </div>
            
            <!-- Subtitle with Enhanced Visibility -->
            <div style="
                font-size: clamp(18px, 2.5vw, 24px);
                font-weight: 500;
                color: #ffffff;
                margin: 0 0 30px 0;
                text-shadow: 0 2px 4px rgba(0,0,0,0.5), 0 1px 2px rgba(0,0,0,0.3);
                opacity: 0.95;
                line-height: 1.4;
                max-width: 600px;
                margin-left: auto;
                margin-right: auto;
                padding: 0 20px;
            ">
                Advanced facial emotion recognition powered by deep learning
            </div>
            
            <!-- Emotions List with Enhanced Design -->
            <div style="
                background: rgba(255, 255, 255, 0.15);
                backdrop-filter: blur(10px);
                border: 1px solid rgba(255, 255, 255, 0.2);
                border-radius: 20px;
                padding: 20px 30px;
                margin: 0 auto;
                max-width: 800px;
                box-shadow: 0 8px 25px rgba(0,0,0,0.2);
            ">
                <div style="
                    font-size: 16px;
                    font-weight: 600;
                    color: #ffffff;
                    margin-bottom: 15px;
                    text-shadow: 0 2px 4px rgba(0,0,0,0.3);
                    letter-spacing: 0.5px;
                ">
                    🎯 DETECTS EMOTIONS:
                </div>
                
                <div style="
                    display: flex;
                    flex-wrap: wrap;
                    justify-content: center;
                    gap: 15px;
                    align-items: center;
                ">
                    <!-- Individual Emotion Tags -->
                    <div style="
                        background: linear-gradient(135deg, #ff6b6b, #ff8e8e);
                        color: white;
                        padding: 8px 16px;
                        border-radius: 25px;
                        font-size: 16px;
                        font-weight: 600;
                        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
                        box-shadow: 0 4px 12px rgba(255, 107, 107, 0.3);
                        border: 1px solid rgba(255,255,255,0.2);
                        transition: all 0.3s ease;
                    ">
                        😠 Angry
                    </div>
                    
                    <div style="
                        background: linear-gradient(135deg, #4ecdc4, #6ee7db);
                        color: white;
                        padding: 8px 16px;
                        border-radius: 25px;
                        font-size: 16px;
                        font-weight: 600;
                        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
                        box-shadow: 0 4px 12px rgba(78, 205, 196, 0.3);
                        border: 1px solid rgba(255,255,255,0.2);
                    ">
                        🤢 Disgust
                    </div>
                    <div style="
                        background: linear-gradient(135deg, #a8e6cf, #88d8a3);
                        color: white;
                        padding: 8px 16px;
                        border-radius: 25px;
                        font-size: 16px;
                        font-weight: 600;
                        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
                        box-shadow: 0 4px 12px rgba(168, 230, 207, 0.3);
                        border: 1px solid rgba(255,255,255,0.2);
                    ">
                        😨 Fear
                    </div>
                    
                    <div style="
                        background: linear-gradient(135deg, #ffd93d, #ffed4e);
                        color: #333;
                        padding: 8px 16px;
                        border-radius: 25px;
                        font-size: 16px;
                        font-weight: 600;
                        text-shadow: none;
                        box-shadow: 0 4px 12px rgba(255, 217, 61, 0.3);
                        border: 1px solid rgba(255,255,255,0.2);
                    ">
                        😊 Happy
                    </div>
                    
                    <div style="
                        background: linear-gradient(135deg, #c7ceea, #a8b5db);
                        color: white;
                        padding: 8px 16px;
                        border-radius: 25px;
                        font-size: 16px;
                        font-weight: 600;
                        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
                        box-shadow: 0 4px 12px rgba(199, 206, 234, 0.3);
                        border: 1px solid rgba(255,255,255,0.2);
                    ">
                        😐 Neutral
                    </div>
                    
                    <div style="
                        background: linear-gradient(135deg, #74b9ff, #0984e3);
                        color: white;
                        padding: 8px 16px;
                        border-radius: 25px;
                        font-size: 16px;
                        font-weight: 600;
                        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
                        box-shadow: 0 4px 12px rgba(116, 185, 255, 0.3);
                        border: 1px solid rgba(255,255,255,0.2);
                    ">
                        😢 Sad
                    </div>
                    
                    <div style="
                        background: linear-gradient(135deg, #fd79a8, #e84393);
                        color: white;
                        padding: 8px 16px;
                        border-radius: 25px;
                        font-size: 16px;
                        font-weight: 600;
                        text-shadow: 0 2px 4px rgba(0,0,0,0.3);
                        box-shadow: 0 4px 12px rgba(253, 121, 168, 0.3);
                        border: 1px solid rgba(255,255,255,0.2);
                    ">
                        😲 Surprise
                    </div>
                </div>
            </div>
            
            <!-- Optional: Add a pulse animation for extra attention -->
            <div style="
                position: absolute;
                top: 20px;
                right: 20px;
                width: 12px;
                height: 12px;
                background: #00ff88;
                border-radius: 50%;
                box-shadow: 0 0 0 0 rgba(0, 255, 136, 0.7);
                animation: pulse 2s infinite;
            "></div>
        </div>
    </div>
    
    <!-- Add CSS animations -->
    <style>
    @keyframes float {
        0% { transform: translateX(-50px) translateY(-50px) rotate(0deg); }
        100% { transform: translateX(-50px) translateY(-50px) rotate(360deg); }
    }
    
    @keyframes pulse {
        0% {
            box-shadow: 0 0 0 0 rgba(0, 255, 136, 0.7);
        }
        70% {
            box-shadow: 0 0 0 10px rgba(0, 255, 136, 0);
        }
        100% {
            box-shadow: 0 0 0 0 rgba(0, 255, 136, 0);
        }
    }
    
    /* Hover effects for emotion tags */
    div[style*="linear-gradient"]:hover {
        transform: translateY(-2px) !important;
        transition: all 0.3s ease !important;
    }
    </style>
    """)

    
    # Main Interface
    with gr.Row(equal_height=True):
        with gr.Column(scale=1, elem_classes="image-container"):
            gr.Markdown("### 📷 Upload Your Image")
            
            image_input = gr.Image(
                label="",
                type="pil",
                sources=["upload", "webcam"],
                height=400,
                show_label=False,
                container=True
            )
            
            with gr.Row():
                predict_btn = gr.Button(
                    "🔍 Analyze Emotion", 
                    variant="primary", 
                    size="lg",
                    elem_classes="btn-primary"
                )
                
                clear_btn = gr.Button(
                    "🗑️ Clear", 
                    size="lg"
                )
            
        with gr.Column(scale=1, elem_classes="output-container"):
            gr.Markdown("### 🎯 Detection Results")
            
            result_display = gr.HTML(
                value="""
                <div style="text-align: center; padding: 60px 20px; background: linear-gradient(135deg, #ddd6fe, #c7d2fe); border-radius: 15px; color: #4c1d95;">
                    <div style="font-size: 60px; margin-bottom: 20px;">🤖</div>
                    <h3 style="margin: 0; color: #6366f1;">Ready to Analyze</h3>
                    <p style="margin: 10px 0; opacity: 0.8;">Upload an image to get started</p>
                </div>
                """,
                show_label=False
            )
    
    # Tips Section
    with gr.Row():
        with gr.Column():
            gr.Markdown(
                get_tips(),
                elem_classes="tips-section"
            )
     # Footer Section - Convert to White Card
    gr.HTML("""
    <div style="
        background: rgba(255, 255, 255, 0.95);
        border-radius: 20px;
        padding: 30px;
        margin: 30px 0 20px 0;
        text-align: center;
        box-shadow: 0 8px 25px rgba(0,0,0,0.15);
        border: 1px solid rgba(255,255,255,0.3);
        backdrop-filter: blur(10px);
    ">
        <div style="color: #2d3748; font-size: 18px; font-weight: 700; margin-bottom: 20px;">
            Built with <span style="color: #ff6b6b; font-size: 20px;">❤️</span> using cutting-edge technology
        </div>
        
        <div style="display: flex; justify-content: center; align-items: center; gap: 20px; flex-wrap: wrap; margin-bottom: 20px;">
            <div style="display: flex; align-items: center; gap: 8px; padding: 8px 16px; background: rgba(45, 55, 72, 0.1); border-radius: 20px; border: 1px solid rgba(45, 55, 72, 0.15);">
                <div style="width: 20px; height: 20px; background: #ff6b6b; border-radius: 50%;"></div>
                <span style="color: #2d3748; font-size: 14px; font-weight: 600;">TensorFlow</span>
            </div>
            
            <div style="display: flex; align-items: center; gap: 8px; padding: 8px 16px; background: rgba(45, 55, 72, 0.1); border-radius: 20px; border: 1px solid rgba(45, 55, 72, 0.15);">
                <div style="width: 20px; height: 20px; background: #feca57; border-radius: 50%;"></div>
                <span style="color: #2d3748; font-size: 14px; font-weight: 600;">Gradio</span>
            </div>
            
            <div style="display: flex; align-items: center; gap: 8px; padding: 8px 16px; background: rgba(45, 55, 72, 0.1); border-radius: 20px; border: 1px solid rgba(45, 55, 72, 0.15);">
                <div style="width: 20px; height: 20px; background: #48bb78; border-radius: 50%;"></div>
                <span style="color: #2d3748; font-size: 14px; font-weight: 600;">🤗 Hugging Face</span>
            </div>
        </div>
        
        <div style="border-top: 1px solid rgba(45, 55, 72, 0.2); padding-top: 15px;">
            <p style="color: #4a5568; margin: 0; font-size: 14px; line-height: 1.5; font-weight: 500;">
                This model demonstrates the power of deep learning in emotion recognition.<br>
                Continuous improvements through research and development.
            </p>
        </div>
    </div>
    """)
    
    # Event Handlers - Single output
    predict_btn.click(
        fn=predict_interface,
        inputs=image_input,
        outputs=result_display,  # Only one output
        show_progress=True
    )

# Clear button stays the same
    clear_btn.click(
        fn=lambda: (None, """
            <div style="text-align: center; padding: 60px 20px; background: rgba(248, 250, 252, 0.95); border-radius: 15px; color: #2d3748; border: 1px solid rgba(45, 55, 72, 0.1);">
                <div style="font-size: 60px; margin-bottom: 20px;">🤖</div>
                <h3 style="margin: 0; color: #2d3748; font-weight: 600;">Ready to Analyze</h3>
                <p style="margin: 10px 0; opacity: 0.8; color: #4a5568;">Upload an image and click Analyze</p>
            </div>
            """),
        outputs=[image_input, result_display]
    )

if __name__ == "__main__":
    demo.launch(
        debug=True,           # Enable debug mode
        show_error=True,      # Show detailed errors  
        inbrowser=True,       # Auto-open browser
        server_name="127.0.0.1",  # Local server
        server_port=7860      # Fixed port
    )