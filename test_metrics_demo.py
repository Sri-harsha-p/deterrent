#!/usr/bin/env python3
"""
Simple demo script to test the performance metrics system
Run this to see how metrics work without running the full bird detection system
"""

import time
from metrics import get_metrics, reset_metrics

def demo_metrics():
    """Demonstrate metrics functionality"""
    print("Performance Metrics Demo\n")
    print("=" * 60)
    
    # Reset metrics for clean demo
    reset_metrics()
    metrics = get_metrics()
    
    # Simulate image detection (fast operations)
    print("\nSimulating image detections...")
    for i in range(5):
        with metrics.timer('image_detection'):
            time.sleep(0.4 + i*0.1)  # Simulate detection taking 0.4-0.8s
        
        # Record detections
        species_list = ['Crow', 'Pigeon', 'Sparrow', 'Myna']
        species = species_list[i % len(species_list)]
        confidence = 0.75 + (i * 0.03)
        
        metrics.record_detection(species)
        metrics.record_confidence(species, confidence)
        print(f"  Detected {species} with {confidence:.2%} confidence")
    
    # Simulate audio detection (slower operations)
    print("\nSimulating audio detection (BirdNET)...")
    for i in range(3):
        with metrics.timer('audio_detection_birdnet'):
            time.sleep(2.0 + i*0.5)  # Simulate BirdNET taking 2-3s
        
        species = ['Crow', 'Pigeon', 'House Crow'][i]
        confidence = 0.82 + (i * 0.02)
        
        metrics.record_detection(species)
        metrics.record_confidence(species, confidence)
        print(f"  Detected {species} with {confidence:.2%} confidence")
    
    # Simulate model validation accuracy
    print("\nSimulating model validation...")
    for i in range(2):
        accuracy = 0.82 + (i * 0.05)  # 82% and 87% accuracy
        metrics.record_accuracy('model_validation', accuracy)
        print(f"  Validation set {i+1}: {accuracy*100:.1f}% accuracy")
    
    # Display results
    print("\n" + "=" * 60)
    print("Showing collected metrics...\n")
    metrics.print_report()
    
    # Save report
    print("Saving metrics report to demo_metrics.json...\n")
    metrics.save_report("demo_metrics.json")
    print("✓ Demo complete! Metrics saved.")
    
    return metrics

if __name__ == "__main__":
    demo_metrics()
