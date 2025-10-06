import streamlit as st
import cv2
import numpy as np
import torch
from PIL import Image
import json
import tempfile
import time
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# Import our custom modules
try:
    from realtime_detect_classify import RealTimeWasteDetector, WasteClassifier, YOLODetector
except ImportError:
    st.error("Required modules not found. Please ensure all files are in the correct directory.")

def load_css():
    """Load custom CSS"""
    st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #4169E1;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .detection-box {
        border: 2px solid #2E8B57;
        border-radius: 0.5rem;
        padding: 1rem;
        margin: 1rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

def get_waste_info():
    """Get information about waste categories"""
    return {
        'cardboard': {
            'description': 'Recyclable paper-based packaging material',
            'color': '#8B4513',
            'disposal': 'Recycle bin (blue)',
            'examples': 'Boxes, packaging, tubes'
        },
        'glass': {
            'description': 'Recyclable glass containers and bottles',
            'color': '#00FFFF',
            'disposal': 'Glass recycling bin',
            'examples': 'Bottles, jars, containers'
        },
        'metal': {
            'description': 'Recyclable metal items',
            'color': '#C0C0C0',
            'disposal': 'Metal recycling bin',
            'examples': 'Cans, foil, metal containers'
        },
        'paper': {
            'description': 'Recyclable paper products',
            'color': '#FFFFFF',
            'disposal': 'Recycle bin (blue)',
            'examples': 'Newspapers, magazines, office paper'
        },
        'plastic': {
            'description': 'Recyclable plastic items',
            'color': '#FF0000',
            'disposal': 'Recycle bin (yellow)',
            'examples': 'Bottles, containers, bags'
        },
        'organic': {
            'description': 'Biodegradable organic waste',
            'color': '#00FF00',
            'disposal': 'Compost bin (brown)',
            'examples': 'Food scraps, garden waste'
        },
        'textile': {
            'description': 'Fabric and clothing items',
            'color': '#FF00FF',
            'disposal': 'Textile recycling or donation',
            'examples': 'Clothes, shoes, fabric'
        },
        'hazardous': {
            'description': 'Dangerous waste requiring special handling',
            'color': '#0000FF',
            'disposal': 'Special hazardous waste facility',
            'examples': 'Batteries, chemicals, electronics'
        },
        'general_waste': {
            'description': 'Non-recyclable general waste',
            'color': '#808080',
            'disposal': 'General waste bin (black)',
            'examples': 'Mixed materials, contaminated items'
        }
    }

def load_training_results():
    """Load training results if available"""
    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
    results_path = project_root / "outputs/training_results.json"

    if results_path.exists():
        with open(results_path, 'r') as f:
            return json.load(f)
    return None

def display_model_info():
    """Display model information and training results"""
    st.markdown('<h2 class="sub-header">🧠 Model Information</h2>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### YOLOv8 Detection")
        st.info("**Model**: YOLOv8n (Nano)\n\n**Purpose**: Object detection in images\n\n**Classes**: 80 COCO classes\n\n**Performance**: Real-time detection")

    with col2:
        st.markdown("### ResNet50 Classification")
        project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
        model_path = project_root / "models/resnet_waste_classifier_best.pth"

        if model_path.exists():
            st.success("**Model**: ResNet50 (Custom trained)\n\n**Purpose**: Waste classification\n\n**Classes**: 9 waste categories\n\n**Status**: ✅ Trained and ready")

            # Load and display training results
            results = load_training_results()
            if results:
                st.markdown("#### Training Results")
                col2_1, col2_2 = st.columns(2)
                with col2_1:
                    st.metric("Test Accuracy", f"{results['test_accuracy']:.2f}%")
                    st.metric("Training Time", f"{results['training_time_minutes']:.1f} min")
                with col2_2:
                    st.metric("Best Val Accuracy", f"{results['best_val_accuracy']:.2f}%")
                    st.metric("Epochs", results['num_epochs'])
        else:
            st.warning("**Model**: ResNet50\n\n**Status**: ⚠️ Not trained yet\n\n**Action**: Run training first")

def classify_single_image():
    """Single image classification interface"""
    st.markdown('<h2 class="sub-header">📸 Single Image Classification</h2>', unsafe_allow_html=True)

    # File uploader
    uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])

    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Original Image")
            st.image(image, caption="Uploaded Image", use_column_width=True)

        with col2:
            st.markdown("#### Detection Results")

            # Convert PIL to OpenCV format
            img_array = np.array(image)
            if len(img_array.shape) == 3:
                img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            else:
                img_cv = img_array

            # Initialize detector
            project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
            resnet_model_path = project_root / "models/resnet_waste_classifier_best.pth"

            try:
                detector = RealTimeWasteDetector(
                    yolo_model_path="yolov8n.pt",
                    resnet_model_path=resnet_model_path if resnet_model_path.exists() else None
                )

                # Process image
                processed_frame = detector.process_frame(img_cv)

                # Convert back to RGB for display
                processed_rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                st.image(processed_rgb, caption="Detection Results", use_column_width=True)

                # Display detection statistics
                if detector.detection_count:
                    st.markdown("#### Detected Items")
                    waste_info = get_waste_info()

                    for waste_type, count in detector.detection_count.items():
                        if waste_type in waste_info:
                            info = waste_info[waste_type]
                            st.markdown(f"""
                            <div class="detection-box">
                                <h4 style="color: {info['color']}">🗂️ {waste_type.title()} ({count} detected)</h4>
                                <p><strong>Description:</strong> {info['description']}</p>
                                <p><strong>Disposal:</strong> {info['disposal']}</p>
                                <p><strong>Examples:</strong> {info['examples']}</p>
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.info("No waste items detected in this image.")

            except Exception as e:
                st.error(f"Error processing image: {str(e)}")

def display_training_charts():
    """Display training charts if available"""
    st.markdown('<h2 class="sub-header">📊 Training Analytics</h2>', unsafe_allow_html=True)

    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")

    # Check for training results
    results = load_training_results()
    if not results:
        st.warning("No training results found. Train the model first.")
        return

    # Training history plots
    history = results['training_history']

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Training & Validation Loss")
        fig, ax = plt.subplots(figsize=(10, 6))
        epochs = range(1, len(history['train_losses']) + 1)
        ax.plot(epochs, history['train_losses'], 'b-', label='Training Loss')
        ax.plot(epochs, history['val_losses'], 'r-', label='Validation Loss')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Model Loss')
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

    with col2:
        st.markdown("#### Training & Validation Accuracy")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(epochs, history['train_accs'], 'b-', label='Training Accuracy')
        ax.plot(epochs, history['val_accs'], 'r-', label='Validation Accuracy')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy (%)')
        ax.set_title('Model Accuracy')
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)

    # Dataset statistics
    st.markdown("#### Dataset Statistics")

    # Load split info
    split_info_path = project_root / "data/split/split_info.json"
    if split_info_path.exists():
        with open(split_info_path, 'r') as f:
            split_info = json.load(f)

        # Create DataFrame for visualization
        df_data = []
        for class_name, info in split_info.items():
            df_data.extend([
                {'Class': class_name, 'Split': 'Train', 'Count': info['train']},
                {'Class': class_name, 'Split': 'Validation', 'Count': info['val']},
                {'Class': class_name, 'Split': 'Test', 'Count': info['test']}
            ])

        df = pd.DataFrame(df_data)

        # Create stacked bar chart
        fig, ax = plt.subplots(figsize=(12, 6))
        pivot_df = df.pivot(index='Class', columns='Split', values='Count')
        pivot_df.plot(kind='bar', stacked=True, ax=ax, colormap='viridis')
        ax.set_title('Dataset Distribution by Class and Split')
        ax.set_xlabel('Waste Class')
        ax.set_ylabel('Number of Images')
        ax.legend(title='Split')
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

def display_waste_guide():
    """Display waste disposal guide"""
    st.markdown('<h2 class="sub-header">♻️ Waste Disposal Guide</h2>', unsafe_allow_html=True)

    waste_info = get_waste_info()

    # Create tabs for different waste categories
    tabs = st.tabs(list(waste_info.keys()))

    for i, (waste_type, info) in enumerate(waste_info.items()):
        with tabs[i]:
            col1, col2 = st.columns([1, 2])

            with col1:
                # Create a colored box representing the waste type
                st.markdown(f"""
                <div style="
                    background-color: {info['color']};
                    height: 100px;
                    border-radius: 10px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    margin-bottom: 1rem;
                ">
                    <h3 style="color: white; text-shadow: 2px 2px 4px rgba(0,0,0,0.8);">
                        {waste_type.title()}
                    </h3>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"**Description:** {info['description']}")
                st.markdown(f"**Proper Disposal:** {info['disposal']}")
                st.markdown(f"**Common Examples:** {info['examples']}")

                # Add specific tips based on waste type
                if waste_type == 'plastic':
                    st.info("💡 **Tip:** Clean containers before recycling and check for recycling symbols.")
                elif waste_type == 'organic':
                    st.info("💡 **Tip:** Compost at home or use municipal organic waste programs.")
                elif waste_type == 'hazardous':
                    st.warning("⚠️ **Warning:** Never put in regular bins. Use designated collection points.")

def main():
    """Main Streamlit application"""
    st.set_page_config(
        page_title="🗑️ Smart Waste Classification System",
        page_icon="♻️",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    load_css()

    # Main header
    st.markdown('<h1 class="main-header">🗑️ Smart Waste Classification System</h1>', unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; font-size: 1.2rem; color: #666;">AI-Powered Waste Detection and Classification using YOLOv8 + ResNet50</p>', unsafe_allow_html=True)

    # Sidebar
    st.sidebar.title("🎛️ Navigation")

    # Add system status to sidebar
    st.sidebar.markdown("### 🖥️ System Status")

    # Check CUDA
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        st.sidebar.success(f"✅ GPU: {gpu_name}")
    else:
        st.sidebar.warning("⚠️ CUDA not available")

    # Check models
    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
    resnet_model_path = project_root / "models/resnet_waste_classifier_best.pth"

    if resnet_model_path.exists():
        st.sidebar.success("✅ ResNet Model: Ready")
    else:
        st.sidebar.warning("⚠️ ResNet Model: Not trained")

    # Navigation menu
    page = st.sidebar.selectbox(
        "Choose a page:",
        ["🏠 Home", "📸 Image Classification", "📊 Training Analytics", "♻️ Waste Guide", "ℹ️ About"]
    )

    # Page routing
    if page == "🏠 Home":
        st.markdown("## Welcome to Smart Waste Classification System!")

        st.markdown("""
        This application uses advanced AI to help classify different types of waste materials. 
        Our system combines **YOLOv8** for object detection and **ResNet50** for precise waste classification.
        
        ### 🚀 Features:
        - **Real-time Detection**: Detect objects in images using YOLOv8
        - **Waste Classification**: Classify detected items into 9 waste categories
        - **Disposal Guidance**: Get proper disposal instructions for each waste type
        - **Training Analytics**: View model performance and dataset statistics
        - **GPU Acceleration**: Optimized for NVIDIA RTX 4050
        
        ### 📱 How to Use:
        1. **Upload an image** in the Image Classification section
        2. **View detection results** with bounding boxes and classifications
        3. **Get disposal guidance** for detected waste items
        4. **Check training progress** in the Analytics section
        """)

        display_model_info()

    elif page == "📸 Image Classification":
        classify_single_image()

    elif page == "📊 Training Analytics":
        display_training_charts()

    elif page == "♻️ Waste Guide":
        display_waste_guide()

    elif page == "ℹ️ About":
        st.markdown("## About This Project")

        st.markdown("""
        ### 🎯 Project Goal
        This Smart Waste Classification System was designed to help improve waste management 
        through AI-powered classification and real-time detection.
        
        ### 🛠️ Technology Stack
        - **YOLOv8**: Object detection (Ultralytics)
        - **ResNet50**: Image classification (PyTorch)
        - **CUDA**: GPU acceleration
        - **Streamlit**: Web interface
        - **OpenCV**: Computer vision operations
        
        ### 📊 Dataset
        - **Total Images**: 18,042
        - **Classes**: 9 waste categories
        - **Sources**: Kaggle Garbage Classification + TrashNet
        - **Split**: 70% Train, 20% Validation, 10% Test
        
        ### 🏆 Performance
        """)

        results = load_training_results()
        if results:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Test Accuracy", f"{results['test_accuracy']:.2f}%")
            with col2:
                st.metric("Training Time", f"{results['training_time_minutes']:.1f} min")
            with col3:
                st.metric("Model Size", "ResNet50")

        st.markdown("""
        ### 👨‍💻 Developer
        **Rizqullah** - AI/ML Engineer  
        Specialized in computer vision and deep learning applications.
        
        ### 📝 License
        This project is for educational and research purposes.
        """)

if __name__ == "__main__":
    main()
