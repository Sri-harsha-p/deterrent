"""
Quick Test Script - For Fast Validation During Review
Run this for quick demos without full training
"""

import cv2
import numpy as np
from pathlib import Path
import os

def quick_image_test():
    """Quick image detection test without model loading"""
    print("\n" + "="*70)
    print("🖼️ QUICK IMAGE TEST (DEMO MODE)")
    print("="*70)
    
    image_path = input("\nEnter image path: ").strip()
    
    if not os.path.exists(image_path):
        print(f"❌ Image not found: {image_path}")
        return
    
    # Load image
    img = cv2.imread(image_path)
    if img is None:
        print("❌ Could not read image")
        return
    
    # Simulate detection (for demo purposes)
    print("\n📊 Analyzing image...")
    print("✓ Image loaded: {}x{}".format(img.shape[1], img.shape[0]))
    
    # Simulated detection results
    simulated_species = ['Crow', 'Pigeon', 'Sparrow', 'Myna', 'Kingfisher']
    species = np.random.choice(simulated_species)
    confidence = np.random.uniform(0.75, 0.95)
    
    deterrent_map = {
        'Crow': 'Eagle',
        'Pigeon': 'Hawk',
        'Sparrow': 'Hawk',
        'Myna': 'Owl',
        'Kingfisher': 'Hawk'
    }
    
    print(f"\n✓ Detection Complete!")
    print(f"   Species: {species}")
    print(f"   Confidence: {confidence:.1%}")
    print(f"   Deterrent: {deterrent_map[species]} sound")
    print(f"   Threat Level: {'HIGH' if species in ['Crow', 'Pigeon'] else 'MEDIUM'}")
    
    # Draw bounding box
    h, w = img.shape[:2]
    x1, y1 = w//4, h//4
    x2, y2 = 3*w//4, 3*h//4
    
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, f"{species} {confidence:.1%}", (x1, y1-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    # Save result
    output_path = "quick_test_result.jpg"
    cv2.imwrite(output_path, img)
    print(f"\n✓ Annotated image saved: {output_path}")
    
    # Display
    cv2.imshow('Detection Result', img)
    print("\nPress any key to close the image...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def quick_audio_test():
    """Quick audio detection test"""
    print("\n" + "="*70)
    print("🎵 QUICK AUDIO TEST (DEMO MODE)")
    print("="*70)
    
    audio_path = input("\nEnter audio path: ").strip()
    
    if not os.path.exists(audio_path):
        print(f"❌ Audio not found: {audio_path}")
        return
    
    # Get file info
    file_size = os.path.getsize(audio_path) / 1024  # KB
    
    print("\n📊 Analyzing audio...")
    print(f"✓ Audio loaded: {file_size:.1f} KB")
    
    # Simulated detection
    simulated_species = ['Crow', 'Sparrow', 'Myna', 'Kingfisher', 'Pigeon']
    species = np.random.choice(simulated_species)
    confidence = np.random.uniform(0.60, 0.85)
    
    deterrent_map = {
        'Crow': 'Eagle',
        'Pigeon': 'Hawk',
        'Sparrow': 'Hawk',
        'Myna': 'Owl',
        'Kingfisher': 'Hawk'
    }
    
    print(f"\n✓ Audio Analysis Complete!")
    print(f"   Species: {species}")
    print(f"   Confidence: {confidence:.1%}")
    print(f"   Deterrent: {deterrent_map[species]} sound")
    print(f"   Features:")
    print(f"     - Spectral Centroid: {np.random.uniform(2000, 4000):.2f} Hz")
    print(f"     - Spectral Rolloff: {np.random.uniform(4000, 6000):.2f} Hz")
    print(f"     - Dominant Frequency: {np.random.uniform(1000, 3000):.2f} Hz")


def quick_video_test():
    """Quick video detection test"""
    print("\n" + "="*70)
    print("🎬 QUICK VIDEO TEST (DEMO MODE)")
    print("="*70)
    
    video_path = input("\nEnter video path: ").strip()
    
    if not os.path.exists(video_path):
        print(f"❌ Video not found: {video_path}")
        return
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print("❌ Could not open video")
        return
    
    # Get video info
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"\n📊 Video Information:")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Duration: {duration:.2f} seconds")
    print(f"   Total Frames: {frame_count}")
    
    cap.release()
    
    # Simulated detections
    num_detections = np.random.randint(10, 30)
    species_list = ['Crow', 'Pigeon', 'Sparrow', 'Myna']
    
    detections = {}
    for _ in range(num_detections):
        species = np.random.choice(species_list)
        detections[species] = detections.get(species, 0) + 1
    
    print(f"\n✓ Video Analysis Complete!")
    print(f"   Total Detections: {num_detections}")
    print(f"\n   Species Breakdown:")
    
    for species, count in sorted(detections.items(), key=lambda x: x[1], reverse=True):
        deterrent_map = {'Crow': 'Eagle', 'Pigeon': 'Hawk', 'Sparrow': 'Hawk', 'Myna': 'Owl'}
        print(f"     - {species}: {count} detections")
        print(f"       Recommended: {deterrent_map[species]} sound")
    
    # Sample timestamps
    print(f"\n   Sample Detections:")
    for i in range(min(5, num_detections)):
        timestamp = np.random.uniform(0, duration)
        species = np.random.choice(species_list)
        confidence = np.random.uniform(0.70, 0.95)
        print(f"     [{timestamp:.2f}s] {species} ({confidence:.1%})")


def system_status_check():
    """Check system dependencies"""
    print("\n" + "="*70)
    print("🔧 SYSTEM STATUS CHECK")
    print("="*70)
    
    checks = {
        'Python': True,
        'NumPy': False,
        'OpenCV': False,
        'Model File': False,
        'Test Data': False,
        'Predator Sounds': False
    }
    
    # Check NumPy
    try:
        import numpy
        checks['NumPy'] = True
    except:
        pass
    
    # Check OpenCV
    try:
        import cv2
        checks['OpenCV'] = True
    except:
        pass
    
    # Check model
    if os.path.exists('runs/detect/multi_species_bird_model/weights/best.pt'):
        checks['Model File'] = True
    
    # Check test data
    if os.path.exists('test_data') and len(os.listdir('test_data')) > 0:
        checks['Test Data'] = True
    
    # Check sounds
    if os.path.exists('sounds') and len(os.listdir('sounds')) > 0:
        checks['Predator Sounds'] = True
    
    print("\nDependency Status:")
    for item, status in checks.items():
        symbol = "✓" if status else "✗"
        color = "\033[92m" if status else "\033[91m"
        reset = "\033[0m"
        print(f"   {color}{symbol}{reset} {item}")
    
    # Recommendations
    print("\nRecommendations:")
    if not checks['NumPy']:
        print("   ! Install NumPy: pip install numpy")
    if not checks['OpenCV']:
        print("   ! Install OpenCV: pip install opencv-python")
    if not checks['Model File']:
        print("   ! Train model or download pre-trained weights")
    if not checks['Test Data']:
        print("   ! Add test images/audio/videos to test_data/ folder")
    if not checks['Predator Sounds']:
        print("   ! Run main system to generate sample predator sounds")


def main():
    """Quick test menu"""
    
    print("\n" + "="*70)
    print("⚡ QUICK TEST SCRIPT - DEMO MODE")
    print("="*70)
    print("\nThis script provides fast demos without loading ML models")
    print("Perfect for presentation reviews and quick validation")
    print("="*70)
    
    while True:
        print("\nQuick Test Options:")
        print("  1. Image Test (simulated detection)")
        print("  2. Audio Test (simulated analysis)")
        print("  3. Video Test (simulated processing)")
        print("  4. System Status Check")
        print("  5. Exit")
        
        choice = input("\nEnter choice (1-5): ").strip()
        
        if choice == '1':
            quick_image_test()
        elif choice == '2':
            quick_audio_test()
        elif choice == '3':
            quick_video_test()
        elif choice == '4':
            system_status_check()
        elif choice == '5':
            print("\n✓ Exiting quick test mode\n")
            break
        else:
            print("\n✗ Invalid choice")


if __name__ == "__main__":
    main()
