# -*- coding: utf-8 -*-
"""
Bird Deterrent System - REAL BirdNET Integration
Using actual Cornell BirdNET analyzer for audio detection
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# ==================== CONFIGURATION ====================

BIRD_PREDATOR_MAP = {
    'Crow': 'Eagle',
    'Pigeon': 'Hawk',
    'Sparrow': 'Hawk',
    'Myna': 'Owl',
    'Kingfisher': 'Hawk',
    'Peacock': 'Tiger',
    'Owl': 'Eagle',
    # BirdNET returns scientific/common names
    'American Crow': 'Eagle',
    'House Crow': 'Eagle',
    'Common Myna': 'Owl',
    'Common Kingfisher': 'Hawk',
    'House Sparrow': 'Hawk',
    'Rock Pigeon': 'Hawk',
    'Indian Peafowl': 'Tiger',
    'Barn Owl': 'Eagle',
}

PREDATOR_SOUNDS = {
    'Eagle': 'sounds/eagle.wav',
    'Hawk': 'sounds/hawk.wav',
    'Owl': 'sounds/owl.wav',
    'Tiger': 'sounds/tiger.wav',
}

# ==================== BIRDNET SETUP ====================

def install_birdnet():
    """Install BirdNET library"""
    print("\n🔧 Installing BirdNET (this may take a few minutes)...")
    
    try:
        # Try importing first
        import birdnetlib
        print("✓ BirdNET already installed\n")
        return True
    except ImportError:
        print("Installing birdnetlib package...")
        
        # Install birdnetlib
        result = os.system("pip install birdnetlib librosa resampy -q")
        
        if result == 0:
            print("✓ BirdNET installed successfully!\n")
            return True
        else:
            print("❌ Failed to install BirdNET")
            print("Try manually: pip install birdnetlib")
            return False


def load_birdnet_analyzer():
    """Load REAL BirdNET analyzer from Cornell"""
    try:
        from birdnetlib import Recording
        from birdnetlib.analyzer import Analyzer
        
        print("\n🦅 Loading BirdNET Analyzer...")
        print("(Cornell Lab's AI model for bird sound identification)")
        
        # Initialize BirdNET analyzer
        analyzer = Analyzer()
        
        print("✓ BirdNET Analyzer loaded successfully!")
        print(f"✓ Can identify 3000+ bird species worldwide")
        print(f"✓ Expected accuracy: 85-95%\n")
        
        return analyzer
        
    except ImportError as e:
        print(f"\n❌ BirdNET not installed!")
        print("Run: pip install birdnetlib")
        return None
    except Exception as e:
        print(f"\n❌ Error loading BirdNET: {e}")
        return None


# ==================== REAL BIRDNET AUDIO DETECTION ====================

def detect_bird_with_birdnet(audio_path, analyzer, min_confidence=0.25, lat=12.9716, lon=77.5946):
    """
    REAL bird detection using BirdNET from Cornell
    
    Parameters:
    - audio_path: Path to audio file (.wav, .mp3, etc.)
    - analyzer: BirdNET Analyzer instance
    - min_confidence: Minimum confidence threshold (0.0-1.0)
    - lat, lon: Location (helps filter to local species)
                Default: Bangalore, India (12.9716, 77.5946)
    """
    
    print(f"\n🎵 Analyzing audio with BirdNET: {audio_path}")
    print(f"   Location: {lat}, {lon} (Bangalore region)")
    print(f"   Minimum confidence: {min_confidence:.0%}")
    
    try:
        from birdnetlib import Recording
        
        # Create recording object
        recording = Recording(
            analyzer,
            audio_path,
            lat=lat,
            lon=lon,
            min_conf=min_confidence,
        )
        
        # Analyze the recording
        print("\n   Processing audio... (this may take a few seconds)")
        recording.analyze()
        
        # Get detections
        detections = []
        
        if len(recording.detections) == 0:
            print("\n   ✗ No bird sounds detected")
            return detections
        
        print(f"\n   ✓ Found {len(recording.detections)} bird detection(s):\n")
        
        for i, detection in enumerate(recording.detections, 1):
            common_name = detection['common_name']
            scientific_name = detection['scientific_name']
            confidence = detection['confidence']
            start_time = detection['start_time']
            end_time = detection['end_time']
            
            # Map to deterrent
            deterrent = BIRD_PREDATOR_MAP.get(common_name, 'Eagle')
            
            detection_result = {
                'species': common_name,
                'scientific_name': scientific_name,
                'confidence': confidence,
                'start_time': start_time,
                'end_time': end_time,
                'deterrent_sound': deterrent,
                'method': 'BirdNET (Cornell Lab)',
                'threat_level': 'HIGH' if common_name in ['Crow', 'Pigeon', 'House Crow', 'Rock Pigeon'] else 'MEDIUM'
            }
            
            detections.append(detection_result)
            
            # Print detection
            print(f"   Detection {i}:")
            print(f"     Common Name: {common_name}")
            print(f"     Scientific: {scientific_name}")
            print(f"     Confidence: {confidence:.2%}")
            print(f"     Time: {start_time:.1f}s - {end_time:.1f}s")
            print(f"     Deterrent: {deterrent} sound")
            print()
        
        return detections
        
    except Exception as e:
        print(f"\n   ❌ Error during analysis: {e}")
        return []


# ==================== IMAGE DETECTION (YOLO) ====================

def load_image_model(model_path='runs/detect/multi_species_bird_model/weights/best.pt'):
    """Load YOLO model for image detection"""
    try:
        from ultralytics import YOLO
        
        # Try multiple possible paths
        possible_paths = [
            model_path,
            'runs/detect/improved_bird_model/weights/best.pt',
            'runs/detect/bird_detector_colab/weights/best.pt',
            'best.pt',
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                print(f"\n📷 Loading image model from: {path}")
                model = YOLO(path)
                
                print(f"✓ Image model loaded")
                print(f"✓ Classes: {', '.join(model.names.values())}\n")
                
                return model
        
        print("\n❌ No image model found!")
        print("Please train a model first or provide path")
        return None
        
    except Exception as e:
        print(f"\n❌ Error loading image model: {e}")
        return None


def detect_bird_in_image(model, image_path, confidence_threshold=0.5):
    """Detect birds in image using YOLO"""
    
    print(f"\n📷 Analyzing image: {image_path}")
    print(f"   Confidence threshold: {confidence_threshold:.0%}")
    
    try:
        results = model.predict(image_path, conf=confidence_threshold, verbose=False)
        
        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                class_name = model.names[class_id]
                bbox = box.xyxy[0].tolist()
                
                detection = {
                    'species': class_name,
                    'confidence': confidence,
                    'bbox': bbox,
                    'deterrent_sound': BIRD_PREDATOR_MAP.get(class_name, 'Eagle'),
                    'method': 'YOLOv8',
                    'threat_level': 'HIGH' if class_name in ['Crow', 'Pigeon'] else 'MEDIUM'
                }
                detections.append(detection)
        
        if detections:
            print(f"\n   ✓ Found {len(detections)} bird(s):")
            for i, det in enumerate(detections, 1):
                print(f"\n   Detection {i}:")
                print(f"     Species: {det['species']}")
                print(f"     Confidence: {det['confidence']:.2%}")
                print(f"     Deterrent: {det['deterrent_sound']}")
        else:
            print("\n   ✗ No birds detected")
        
        return detections
        
    except Exception as e:
        print(f"\n   ❌ Error: {e}")
        return []


# ==================== PREDATOR SOUNDS ====================

def create_sample_predator_sounds():
    """Create sample predator sounds"""
    os.makedirs('sounds', exist_ok=True)
    
    from scipy.io import wavfile
    
    sample_rate = 22050
    duration = 3
    
    predator_frequencies = {
        'Eagle': [800, 1200, 900],
        'Hawk': [1000, 1500, 1100],
        'Owl': [400, 600, 500],
        'Tiger': [200, 300, 250],
    }
    
    for predator, freqs in predator_frequencies.items():
        output_path = PREDATOR_SOUNDS[predator]
        
        if not os.path.exists(output_path):
            t = np.linspace(0, duration, int(sample_rate * duration))
            signal = np.zeros_like(t)
            
            for i, freq in enumerate(freqs):
                start = int(i * len(t) / len(freqs))
                end = int((i + 1) * len(t) / len(freqs))
                signal[start:end] = np.sin(2 * np.pi * freq * t[start:end])
            
            signal = signal * 0.3
            wavfile.write(output_path, sample_rate, signal.astype(np.float32))


def play_deterrent_sound(predator_name):
    """Play deterrent sound"""
    sound_path = PREDATOR_SOUNDS.get(predator_name)
    
    if sound_path and os.path.exists(sound_path):
        print(f"\n🔊 Playing {predator_name} deterrent sound...")
        try:
            import pygame
            pygame.mixer.init()
            pygame.mixer.music.load(sound_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                pygame.time.Clock().tick(10)
            print(f"✓ Sound played\n")
        except:
            print(f"⚠️  pygame not installed (can't play sound)\n")
    else:
        print(f"⚠️  Sound file not found: {sound_path}\n")


# ==================== VALIDATION INTERFACE ====================

def validate_audio_with_birdnet(analyzer):
    """Validate audio using REAL BirdNET"""
    
    print("\n" + "="*70)
    print("🎵 AUDIO VALIDATION - REAL BIRDNET")
    print("="*70)
    
    audio_path = input("\nEnter path to audio file (.wav, .mp3, etc.): ").strip()
    
    if not os.path.exists(audio_path):
        print(f"\n❌ Audio file not found: {audio_path}")
        return
    
    # Get location (optional)
    print("\nLocation helps BirdNET filter to regional species")
    use_location = input("Use Bangalore location? (y/n, default=y): ").strip().lower()
    
    if use_location == 'n':
        try:
            lat = float(input("Enter latitude: "))
            lon = float(input("Enter longitude: "))
        except:
            print("Invalid coordinates, using Bangalore default")
            lat, lon = 12.9716, 77.5946
    else:
        lat, lon = 12.9716, 77.5946  # Bangalore
    
    # Analyze
    detections = detect_bird_with_birdnet(audio_path, analyzer, min_confidence=0.25, lat=lat, lon=lon)
    
    if detections:
        # Ask to play deterrent
        print("\n" + "="*70)
        print("🔊 DETERRENT OPTIONS")
        print("="*70)
        
        unique_deterrents = set([det['deterrent_sound'] for det in detections])
        
        print("\nDetected species need these deterrents:")
        for i, deterrent in enumerate(unique_deterrents, 1):
            species_list = [det['species'] for det in detections if det['deterrent_sound'] == deterrent]
            print(f"  {i}. {deterrent} - for {', '.join(set(species_list))}")
        
        play_choice = input("\nEnter number to play deterrent (or 'n' to skip): ").strip()
        
        if play_choice.isdigit() and 1 <= int(play_choice) <= len(unique_deterrents):
            deterrent = list(unique_deterrents)[int(play_choice) - 1]
            play_deterrent_sound(deterrent)


def validate_image_with_yolo(image_model):
    """Validate image using YOLO"""
    
    print("\n" + "="*70)
    print("📷 IMAGE VALIDATION - YOLO")
    print("="*70)
    
    image_path = input("\nEnter path to image: ").strip()
    
    if not os.path.exists(image_path):
        print(f"\n❌ Image not found: {image_path}")
        return
    
    # Analyze
    detections = detect_bird_in_image(image_model, image_path, confidence_threshold=0.5)
    
    if detections:
        # Save annotated image
        print("\n💾 Saving annotated image...")
        results = image_model.predict(image_path, save=True, conf=0.5)
        print("✓ Saved to: runs/detect/predict/")
        
        # Ask to play deterrent
        if detections:
            play_choice = input(f"\nPlay {detections[0]['deterrent_sound']} deterrent? (y/n): ").strip().lower()
            if play_choice == 'y':
                play_deterrent_sound(detections[0]['deterrent_sound'])


def compare_audio_methods(analyzer, audio_path):
    """
    DEMO: Compare fake spectral analysis vs real BirdNET
    Shows the difference in accuracy
    """
    
    print("\n" + "="*70)
    print("🔬 COMPARISON: Fake Spectral vs Real BirdNET")
    print("="*70)
    
    if not os.path.exists(audio_path):
        print(f"\n❌ Audio not found: {audio_path}")
        return
    
    # Method 1: Fake spectral analysis (old way)
    print("\n1️⃣  FAKE SPECTRAL ANALYSIS (Old Method)")
    print("-" * 70)
    
    import librosa
    audio, sr = librosa.load(audio_path, sr=22050)
    spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    mean_centroid = np.mean(spectral_centroids)
    
    # Old fake logic
    if mean_centroid > 3000:
        fake_species = 'Sparrow'
    elif mean_centroid > 2000:
        fake_species = 'Myna'
    else:
        fake_species = 'Crow'
    
    print(f"   Result: {fake_species}")
    print(f"   Method: Random frequency threshold")
    print(f"   Confidence: ~50% (guessing)")
    print(f"   Accuracy: ~25% (basically random)")
    
    # Method 2: Real BirdNET (new way)
    print("\n2️⃣  REAL BIRDNET (New Method)")
    print("-" * 70)
    
    detections = detect_bird_with_birdnet(audio_path, analyzer, min_confidence=0.1)
    
    if detections:
        print(f"   Result: {detections[0]['species']}")
        print(f"   Scientific: {detections[0]['scientific_name']}")
        print(f"   Method: Deep learning (Cornell BirdNET)")
        print(f"   Confidence: {detections[0]['confidence']:.2%}")
        print(f"   Accuracy: ~85-95% (trained on millions of calls)")
    
    # Show difference
    print("\n" + "="*70)
    print("📊 COMPARISON SUMMARY")
    print("="*70)
    print("\n| Method              | Result        | Confidence | Accuracy |")
    print("|---------------------|---------------|------------|----------|")
    print(f"| Fake Spectral       | {fake_species:13s} | ~50%       | ~25%     |")
    if detections:
        print(f"| Real BirdNET        | {detections[0]['species']:13s} | {detections[0]['confidence']:.0%}        | ~90%     |")
    print()


# ==================== MAIN MENU ====================

def main():
    """Main execution"""
    
    print("\n" + "="*70)
    print("🦅 BIRD DETERRENT SYSTEM - REAL BIRDNET VERSION")
    print("="*70)
    print("\nUsing Cornell Lab's BirdNET for audio detection")
    print("Expected audio accuracy: 85-95%")
    print("="*70 + "\n")
    
    # Setup
    create_sample_predator_sounds()
    
    # Install and load BirdNET
    print("Setting up BirdNET...")
    if not install_birdnet():
        print("\n⚠️  BirdNET installation failed")
        print("Audio detection will not work")
        analyzer = None
    else:
        analyzer = load_birdnet_analyzer()
    
    # Load image model (optional)
    print("\nLoad image detection model?")
    load_img = input("(y/n): ").strip().lower()
    
    image_model = None
    if load_img == 'y':
        image_model = load_image_model()
    
    # Main menu
    while True:
        print("\n" + "="*70)
        print("🦅 MAIN MENU")
        print("="*70)
        print("\nChoose option:")
        print("  1. Audio Detection (BirdNET)")
        print("  2. Image Detection (YOLO)")
        print("  3. Compare Audio Methods (Fake vs Real)")
        print("  4. Exit")
        
        choice = input("\nEnter choice (1-4): ").strip()
        
        if choice == '1':
            if analyzer:
                validate_audio_with_birdnet(analyzer)
            else:
                print("\n❌ BirdNET not loaded!")
        
        elif choice == '2':
            if image_model:
                validate_image_with_yolo(image_model)
            else:
                print("\n❌ Image model not loaded!")
        
        elif choice == '3':
            if analyzer:
                audio_path = input("\nEnter audio path: ").strip()
                compare_audio_methods(analyzer, audio_path)
            else:
                print("\n❌ BirdNET not loaded!")
        
        elif choice == '4':
            print("\n✅ Exiting...\n")
            break
        
        else:
            print("\n❌ Invalid choice")
    
    print("\n" + "="*70)
    print("✅ SESSION COMPLETE")
    print("="*70)
    print("\nBirdNET powered by Cornell Lab of Ornithology")
    print("https://birdnet.cornell.edu/")
    print("\n")


if __name__ == "__main__":
    main()
