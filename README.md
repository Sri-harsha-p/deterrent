# 🦅 Complete Bird Deterrent System

A comprehensive bird detection and deterrent system using AI for image, audio, and video analysis.

## 🎯 Features

- **Image Detection**: Detect birds in photos using YOLOv8
- **Audio Detection**: Identify bird species from sound using spectral analysis
- **Video Detection**: Analyze video streams for both visual and audio bird presence
- **Automated Deterrent**: Play predator sounds to deter specific bird species
- **Multi-species Support**: Crow, Pigeon, Sparrow, Myna, Kingfisher, Peacock, Owl

## 📋 Requirements

- Python 3.8 or higher
- CUDA-capable GPU (optional, for faster training)
- ffmpeg (for video audio extraction)

## 🚀 Installation

### Step 1: Clone or Download the Code

```bash
# Create project directory
mkdir bird_deterrent
cd bird_deterrent

# Copy the main script and requirements.txt to this directory
```

### Step 2: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

### Step 3: Install ffmpeg (for video processing)

**Linux:**
```bash
sudo apt-get install ffmpeg
```

**macOS:**
```bash
brew install ffmpeg
```

**Windows:**
Download from https://ffmpeg.org/download.html and add to PATH

## 📁 Project Structure

```
bird_deterrent/
├── bird_deterrent_system.py    # Main system file
├── requirements.txt             # Python dependencies
├── sounds/                      # Predator sound files (auto-created)
│   ├── eagle.wav
│   ├── hawk.wav
│   ├── owl.wav
│   └── tiger.wav
├── test_data/                   # Your test files (create this)
│   ├── images/
│   ├── audio/
│   └── videos/
└── runs/                        # Training outputs (auto-created)
```

## 🎮 Usage

### Quick Start

```bash
python bird_deterrent_system.py
```

### First-Time Setup

When you run the script for the first time:

1. **Choose Training Option:**
   - Option 1: Train new model (recommended first time, takes 1-2 hours)
   - Option 2: Load existing model
   - Option 3: Skip to validation

2. **Model Training (if Option 1):**
   - Downloads bird dataset from Roboflow
   - Trains YOLOv8 model for ~50 epochs
   - Saves best model to `runs/detect/multi_species_bird_model/weights/best.pt`

3. **Audio Model:**
   - Choose whether to load audio analysis capabilities
   - Currently uses spectral analysis (lightweight)

### Validation Menu

After setup, you'll see the main validation menu:

```
🦅 BIRD DETERRENT SYSTEM - VALIDATION MODE
========================================

Choose validation method:
  1. Image Detection
  2. Audio Detection
  3. Video Detection (Image + Audio)
  4. Exit
```

### 1. Image Detection

```bash
Enter choice: 1
Enter path to bird image: test_data/images/crow.jpg
```

**Output:**
- Detects bird species with confidence score
- Shows threat level (HIGH/MEDIUM)
- Recommends deterrent sound
- Option to play predator sound
- Saves annotated image

**Example:**
```
✓ Found 1 bird(s):

Detection 1:
  Species: Crow
  Confidence: 89.34%
  Threat Level: HIGH
  Deterrent: Eagle sound

Play Eagle deterrent sound? (y/n): y
🔊 Playing Eagle sound...
```

### 2. Audio Detection

```bash
Enter choice: 2
Enter path to bird audio file: test_data/audio/bird_chirp.wav
```

**Output:**
- Analyzes audio spectrum
- Identifies likely bird species
- Shows spectral features
- Option to play deterrent

**Features Analyzed:**
- Spectral centroid (brightness of sound)
- Spectral rolloff (high-frequency content)
- MFCCs (timbre characteristics)

### 3. Video Detection

```bash
Enter choice: 3
Enter path to video file: test_data/videos/birds_flying.mp4
Analyze audio track as well? (y/n): y
```

**Output:**
- Processes video frames for visual detection
- Extracts and analyzes audio track
- Shows timestamps of detections
- Species breakdown and counts
- Option to play appropriate deterrent

## 🎵 Predator Sound Files

The system includes these predator mappings:

| Bird Species | Predator Sound |
|--------------|----------------|
| Crow         | Eagle          |
| Pigeon       | Hawk           |
| Sparrow      | Hawk           |
| Myna         | Owl            |
| Kingfisher   | Hawk           |
| Peacock      | Tiger          |
| Owl          | Eagle          |

### Using Real Predator Sounds

The system auto-generates simple test tones. For production:

1. Download real predator sounds from:
   - https://www.xeno-canto.org/ (bird calls)
   - https://freesound.org/ (free sound effects)
   - Commercial sound libraries

2. Replace files in `sounds/` directory:
   ```bash
   sounds/eagle.wav   # Replace with real eagle call
   sounds/hawk.wav    # Replace with real hawk call
   sounds/owl.wav     # Replace with real owl call
   sounds/tiger.wav   # Replace with real tiger roar
   ```

3. Ensure files are:
   - WAV format
   - 22050 Hz sample rate
   - 2-5 seconds duration
   - Clear, high-quality recordings

## 🧪 Testing

### Prepare Test Data

Create test data directory:

```bash
mkdir -p test_data/{images,audio,videos}
```

### Download Sample Data

**Images:**
- Use your training dataset validation images
- Or download from: https://www.pexels.com/search/birds/

**Audio:**
- Bird calls from: https://www.xeno-canto.org/
- Search for: Crow, Pigeon, Sparrow, etc.
- Download as MP3/WAV

**Videos:**
- Record your own bird videos
- Or use: https://www.pexels.com/videos/

### Sample Test Commands

```python
# Test image
python bird_deterrent_system.py
# Choose: 1 (Load existing model)
# Then: 1 (Image detection)
# Path: test_data/images/crow.jpg

# Test audio
python bird_deterrent_system.py
# Choose: 1 (Load existing model)
# Then: 2 (Audio detection)
# Path: test_data/audio/bird_chirp.wav

# Test video
python bird_deterrent_system.py
# Choose: 1 (Load existing model)
# Then: 3 (Video detection)
# Path: test_data/videos/garden_birds.mp4
```

## 🔧 Advanced Configuration

### Modify Detection Threshold

In `bird_deterrent_system.py`:

```python
# Line ~248
def detect_bird_in_image(model, image_path, confidence_threshold=0.25):
    # Change 0.25 to 0.5 for stricter detection
    # Change to 0.1 for more lenient detection
```

### Add New Bird Species

```python
# Add to BIRD_PREDATOR_MAP (Line ~35)
BIRD_PREDATOR_MAP = {
    'Crow': 'Eagle',
    'YourBirdSpecies': 'YourPredator',  # Add here
}

# Add predator sound file
PREDATOR_SOUNDS = {
    'Eagle': 'sounds/eagle.wav',
    'YourPredator': 'sounds/your_predator.wav',  # Add here
}
```

### Adjust Video Processing Speed

```python
# Line ~429 - Process more/fewer frames
process_every_n_frames = max(1, fps // 2)  # Change divisor
# fps // 1 = every frame (slow, accurate)
# fps // 2 = every 0.5 seconds (default)
# fps // 5 = every 0.2 seconds (faster)
```

## 📊 For Your Final Year Review

### Key Points to Present

1. **Multi-Modal Detection:**
   - Vision-based (YOLOv8)
   - Audio-based (Spectral Analysis)
   - Video-based (Combined)

2. **Real-time Capabilities:**
   - Fast inference (<100ms per image)
   - Streaming video support
   - Automated response system

3. **Practical Application:**
   - Airport bird strikes prevention
   - Agricultural crop protection
   - Urban area bird control
   - Wildlife conservation

4. **Technical Stack:**
   - Deep Learning: YOLOv8, TensorFlow
   - Audio Processing: Librosa, Scipy
   - Computer Vision: OpenCV
   - Deployment Ready: AWS compatible

### Demo Script for Review

```bash
# 1. Show image detection
"First, I'll demonstrate bird detection in images..."
[Show crow image detection → 89% confidence → Eagle deterrent]

# 2. Show audio detection
"Next, audio-based detection from bird calls..."
[Play bird sound → Spectral analysis → Species identified]

# 3. Show video detection
"Finally, real-time video with both visual and audio..."
[Process video → Multiple detections → Timestamp tracking]

# 4. Explain deterrent logic
"The system maps each species to natural predators..."
[Show BIRD_PREDATOR_MAP → Play Eagle sound]

# 5. Discuss AWS deployment
"This runs locally now, but is ready for cloud deployment..."
[Mention S3, Lambda, SageMaker, IoT integration]
```

## 🚀 AWS Deployment (Future)

### Recommended AWS Architecture

```
┌─────────────┐
│   Camera    │──┐
│   + Mic     │  │
└─────────────┘  │
                 ├──> IoT Core ──> Lambda ──> SageMaker
┌─────────────┐  │                              (Model)
│  Drone Cam  │──┤                                 │
└─────────────┘  │                                 ├──> DynamoDB
                 │                                 │    (Logs)
┌─────────────┐  │                                 │
│   Video     │──┘                                 ├──> SNS
│   Upload    │                                    │    (Alerts)
└─────────────┘                                    │
                                                   ├──> S3
                                                        (Storage)
```

### Services Needed

- **EC2/Lambda**: Run detection models
- **SageMaker**: Host YOLO model
- **S3**: Store videos/images/sounds
- **IoT Core**: Connect sensors/cameras
- **DynamoDB**: Store detection logs
- **SNS**: Send alerts
- **CloudWatch**: Monitoring

### Estimated Costs (Monthly)

- **Development**: ~$50-100/month
- **Production (small scale)**: ~$200-500/month
- **Production (large scale)**: $1000+/month

## 🐛 Troubleshooting

### Model Not Found

```bash
Error: Model not found at runs/detect/...
```
**Solution:** Train the model first (Option 1 in menu)

### Audio File Error

```bash
Could not extract audio from video
```
**Solution:** Install ffmpeg (see Installation section)

### Low Detection Confidence

```bash
Confidence: 23.45% (below threshold)
```
**Solution:** 
- Use better quality images/videos
- Ensure good lighting
- Reduce confidence threshold in code

### No Predator Sound Playing

```bash
⚠ Deterrent sound not found
```
**Solution:**
- System creates sample sounds automatically
- For real sounds, download and replace in `sounds/` directory

## 📚 References

- **YOLOv8**: https://github.com/ultralytics/ultralytics
- **BirdNET**: https://birdnet.cornell.edu/
- **Roboflow**: https://roboflow.com/
- **Xeno-canto**: https://www.xeno-canto.org/ (bird sounds)

## 👥 Credits

- Dataset: Roboflow Birds Detection
- YOLO Model: Ultralytics
- Audio Analysis: Librosa
- Bird Sound Reference: Cornell BirdNET

## 📄 License

This project is for educational purposes (Final Year Project).

## 🤝 Contributing

Feel free to improve:
- Add more bird species
- Improve audio classification
- Optimize detection speed
- Enhance UI/UX

---

**Good luck with your final year review! 🎓**

For questions or issues, check the troubleshooting section or review the code comments.
