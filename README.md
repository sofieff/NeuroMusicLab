# 🧠 EEG Motor Imagery Music Composer

A sophisticated machine learning application that transforms brain signals into music compositions using motor imagery classification. This system uses a trained ShallowFBCSPNet model to classify different motor imagery tasks from EEG data and creates layered musical compositions based on the classification results.

## 🎯 Features

- **Real-time EEG Classification**: Uses ShallowFBCSPNet architecture for motor imagery classification
- **Music Composition**: Automatically creates layered music compositions from classification results
- **Interactive Gradio Interface**: User-friendly web interface for real-time interaction
- **Six Motor Imagery Classes**: Left/right hand, left/right leg, tongue, and neutral states
- **Sound Mapping**: Each motor imagery class is mapped to different musical instruments
- **Composition Management**: Save, clear, and manage your musical creations

## 🏗️ Architecture

### Project Structure
```
├── app.py                    # Main Gradio application
├── classifier.py             # Motor imagery classifier with ShallowFBCSPNet
├── data_processor.py         # EEG data loading and preprocessing
├── sound_library.py          # Sound management and composition system
├── config.py                 # Configuration settings
├── requirements.txt          # Python dependencies
├── SoundHelix-Song-1/        # Audio files for different instruments
│   ├── bass.wav
│   ├── drums.wav
│   ├── other.wav
│   └── vocals.wav
└── src/                      # Additional source files
    ├── model.py
    ├── preprocessing.py
    ├── train.py
    └── visualize.py
```

### System Components

1. **EEGDataProcessor** (`data_processor.py`)
   - Loads and processes .mat EEG files
   - Handles epoching and preprocessing
   - Simulates real-time data for demo purposes

2. **MotorImageryClassifier** (`classifier.py`)
   - Implements ShallowFBCSPNet model
   - Performs real-time classification
   - Provides confidence scores and probability distributions

3. **SoundManager** (`sound_library.py`)
   - Maps classifications to audio files
   - Manages composition layers
   - Handles audio file loading and playback

4. **Gradio Interface** (`app.py`)
   - Web-based user interface
   - Real-time visualization
   - Composition management tools

## 🚀 Quick Start

### Requirements

Python 3.9–3.11 recommended. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### How to run (Gradio)

Local launch:

```bash
python app.py
```

This starts a server on `http://127.0.0.1:7860` by default.

#
