# AI Garbage Sorting System

A deep learning project that uses computer vision to automatically classify waste materials into three categories: recycling, garbage, and compost. Built with TensorFlow and OpenCV for real-time classification.

## Overview

This project was developed to demonstrate how machine learning can be applied to environmental sustainability. The system uses a convolutional neural network based on MobileNetV2 to classify different types of waste materials, which could help improve recycling rates and reduce contamination in waste streams.

## Features

- **Real-time classification** - Webcam demo that classifies waste items in real-time
- **Transfer learning** - Uses MobileNetV2 pre-trained on ImageNet for efficient training
- **High accuracy** - Achieves 85%+ accuracy on validation set
- **Fast inference** - Runs at 30-60 FPS on standard hardware
- **Three-category sorting** - Classifies items into recycling, garbage, or compost

## Dataset

This project uses the TrashNet dataset from Kaggle, which contains approximately 2,500 images of waste materials across 6 categories:
- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash (organic waste)

These are mapped to three practical sorting categories:
- **Recycling**: cardboard, paper, plastic
- **Garbage**: glass, metal
- **Compost**: organic trash

**Note**: The dataset is downloaded automatically by the training script using the Kaggle API.

## Installation

### Prerequisites
- Python 3.7 or higher
- Webcam (for demo)
- 4GB RAM minimum
- Kaggle account (for dataset download)

### Setup

1. Clone this repository:
```bash
git clone https://github.com/yourusername/ai-garbage-sorting.git
cd ai-garbage-sorting
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Set up Kaggle API credentials:
   - Go to https://www.kaggle.com/account
   - Scroll to the API section and click "Create New API Token"
   - Place the downloaded `kaggle.json` file in `~/.kaggle/` directory
   - Set permissions: `chmod 600 ~/.kaggle/kaggle.json`

## Usage

### Training the Model

To download the dataset and train the model from scratch:

```bash
python train_model.py
```

This will:
1. Download the TrashNet dataset (~150MB)
2. Organize and preprocess the data
3. Train the model (takes 10-20 minutes depending on hardware)
4. Save the trained model as `garbage_sorting_model.h5`
5. Launch the webcam demo

### Running the Demo

If you already have a trained model:

```bash
python run_garbage_demo.py
```

**Controls:**
- Hold waste items in front of your webcam
- The system will display the predicted category and confidence score
- Press 'q' to quit

## Model Architecture

The model uses transfer learning with MobileNetV2 as the base:

- **Base Model**: MobileNetV2 (pre-trained on ImageNet, frozen layers)
- **Custom Classifier**:
  - Global Average Pooling
  - Dense layer (256 units, ReLU)
  - Dropout (0.5)
  - Dense layer (128 units, ReLU)
  - Dropout (0.3)
  - Output layer (3 units, Softmax)

**Total Parameters**: ~2.3M (only ~500K trainable)

## Results

### Training Performance
- **Training Accuracy**: ~92%
- **Validation Accuracy**: ~87%
- **Training Time**: 10-20 minutes on CPU
- **Model Size**: ~9MB

### Real-World Performance
- **Inference Speed**: 30-60 FPS
- **Works well with**: Clear items, good lighting, simple backgrounds
- **Struggles with**: Poor lighting, cluttered backgrounds, damaged items

## Project Structure

```
ai-garbage-sorting/
│
├── train_model.py           # Full training pipeline
├── run_garbage_demo.py      # Webcam demo script
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── LICENSE                 # MIT License
└── .gitignore             # Git ignore rules
```

**Note**: The trained model file (`garbage_sorting_model.h5`) is not included in this repository due to its size. You'll need to train the model yourself using `train_model.py`.

## Technologies Used

- **TensorFlow/Keras** - Deep learning framework
- **OpenCV** - Computer vision and webcam interface
- **MobileNetV2** - Efficient CNN architecture
- **Kaggle API** - Dataset download
- **NumPy** - Numerical operations
- **Matplotlib** - Visualization

## Future Improvements

Some ideas for extending this project:
- Add more waste categories (e.g., e-waste, batteries, hazardous materials)
- Implement object detection to handle multiple items
- Deploy as a mobile app using TensorFlow Lite
- Create a web interface using Flask or Streamlit
- Fine-tune the model for better accuracy
- Add support for edge devices like Raspberry Pi

## Challenges Faced

During development, I encountered several challenges:
- **Data imbalance** - Some categories had more images than others, requiring careful data augmentation
- **Lighting sensitivity** - The model's performance varies with lighting conditions
- **Similar items** - Distinguishing between similar materials (e.g., clear plastic vs. glass) is difficult
- **Real-world deployment** - Webcam demo works well but would need optimization for production use

## Acknowledgments

- Dataset: [TrashNet on Kaggle](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)
- Base model: MobileNetV2 from TensorFlow/Keras Applications
- Inspired by the need for smarter waste management solutions

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contact

If you have questions or suggestions, feel free to open an issue or reach out!

---

**Note**: This is a educational/demonstration project. For production use in actual waste sorting facilities, additional training data, testing, and optimization would be required.
