# Performance Metrics Guide

The Bird Deterrent System now includes comprehensive performance metrics tracking. This guide explains what metrics are captured and how to use them.

## Overview

The metrics system automatically tracks:
- **Inference timing** - How long each detection takes
- **Detection accuracy** - Success rate on validation datasets
- **Confidence scores** - Statistical analysis of detection confidence by species
- **Session statistics** - Overall system performance during your session

## Metrics Collected

### 1. Timing Metrics
Tracks execution time for all major operations:
- `image_detection` - YOLOv8 inference on images
- `audio_detection_birdnet` - BirdNET audio analysis
- `audio_detection_spectral` - Spectral analysis audio detection
- `total_session` - Total session duration

For each operation, the system records:
- **Count** - Number of times the operation ran
- **Mean** - Average execution time
- **Min/Max** - Fastest and slowest times
- **Total** - Cumulative time spent
- **Stdev** - Standard deviation (variability)

### 2. Detection Metrics
Tracks what birds are detected:
- **Total Detections** - Overall number of detections
- **Unique Species** - How many different species detected
- **Detections by Species** - Count for each species

### 3. Confidence Statistics
For each detected species:
- **Sample Count** - Number of detections
- **Mean Confidence** - Average confidence score
- **Median Confidence** - Middle value confidence
- **Range** - Min/max confidence values
- **Std Dev** - Variability in confidence

Example:
```
Crow:
  Samples: 5
  Mean:    0.8523 (85.23%)
  Median:  0.8612 (86.12%)
  Range:   0.7821 - 0.9156
```

### 4. Accuracy Metrics
Model validation accuracy:
- `model_validation` - Accuracy % on test dataset samples

## How to Use

### Automatic Tracking
Metrics are automatically tracked for all operations - no configuration needed!

### View Metrics
At the end of your session:
```
Done

Display performance metrics? (y/n): y
```

This displays a detailed report including all metrics collected.

### Save Metrics
Save metrics to a JSON file for later analysis:
```
Save metrics to file? (y/n): y
```

Creates `metrics_report.json` with all data in structured format.

## Example Output

```
============================================================
PERFORMANCE METRICS REPORT
============================================================

Session Duration: 45.23s

--- TIMING METRICS ---

image_detection:
  Calls: 12
  Mean:  523.45ms
  Min:   412.33ms
  Max:   687.92ms
  Total: 6.28s
  Stdev: 89.12ms

audio_detection_birdnet:
  Calls: 3
  Mean:  8234.56ms
  Min:   7892.12ms
  Max:   8876.34ms
  Total: 24.70s

--- DETECTION SUMMARY ---
Total Detections: 15
Unique Species: 4

Detections by Species:
  Crow: 6
  Pigeon: 5
  Sparrow: 3
  Myna: 1

--- CONFIDENCE STATISTICS ---

Crow:
  Samples: 6
  Mean:    0.8421 (84.21%)
  Median:  0.8512 (85.12%)
  Range:   0.7834 - 0.9123

--- ACCURACY METRICS ---
model_validation: 87.50% (8 samples)

============================================================
```

## JSON Report Format

The saved JSON file contains:
```json
{
  "timestamp": "2024-10-25T14:30:45.123456",
  "session_duration": 45.23,
  "timings": {
    "image_detection": {
      "count": 12,
      "mean": 0.52345,
      "min": 0.41233,
      "max": 0.68792,
      "total": 6.28
    }
  },
  "detections": {
    "total": 15,
    "by_species": {
      "Crow": 6,
      "Pigeon": 5
    },
    "unique_species": 4
  },
  "confidences": {
    "Crow": {
      "count": 6,
      "mean": 0.8421,
      "min": 0.7834,
      "max": 0.9123,
      "median": 0.8512
    }
  },
  "accuracies": {
    "model_validation": 0.875
  }
}
```

## Performance Optimization Tips

### If image detection is slow:
- Check mean `image_detection` timing
- If > 500ms per image, consider:
  - Using smaller image size (IMG_SIZE in config)
  - Enabling GPU with CUDA
  - Using faster model variant (yolov8n vs yolov8m)

### If audio detection is slow:
- BirdNET analysis takes time (~8-15s per minute of audio)
- This is normal - consider:
  - Processing shorter audio clips
  - Using spectral analysis for faster results

### Improving accuracy:
- Check confidence statistics for each species
- If mean confidence < 0.70, model may need retraining
- Review `model_validation` accuracy
- If < 80%, consider:
  - Adding more training data
  - Adjusting confidence threshold
  - Fine-tuning model parameters

## Programmatic Access

You can also access metrics in your code:

```python
from metrics import get_metrics

metrics = get_metrics()

# Get timing stats
timing = metrics.get_timing_stats('image_detection')
print(f"Mean detection time: {timing['mean']*1000:.2f}ms")

# Get detection summary
summary = metrics.get_detection_summary()
print(f"Total detections: {summary['total']}")

# Get confidence stats
conf = metrics.get_confidence_stats('Crow')
print(f"Crow confidence: {conf['mean']:.2%}")

# Print full report
metrics.print_report()

# Save to file
metrics.save_report("my_metrics.json")
```

## Metrics Reset

To start fresh metrics collection:
```python
from metrics import reset_metrics

reset_metrics()  # Clears all previous metrics
```

The main script automatically resets metrics at the start of each session.
