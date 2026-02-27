# Performance Metrics Module for Bird Deterrent System

import time
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
from contextlib import contextmanager
from collections import defaultdict
import statistics

class PerformanceMetrics:
    """Track and report performance metrics for bird detection system"""
    
    def __init__(self):
        self.timings: Dict[str, List[float]] = defaultdict(list)
        self.accuracies: Dict[str, List[float]] = defaultdict(list)
        self.confidences: Dict[str, List[float]] = defaultdict(list)
        self.detections_count: Dict[str, int] = defaultdict(int)
        self.classification_metrics: Dict[str, Dict[str, float]] = {}  # Species -> {precision, recall, f1}
        self.start_time = datetime.now()
        self.session_start = time.time()
        
    @contextmanager
    def timer(self, operation_name: str):
        """Context manager for timing operations"""
        start = time.time()
        try:
            yield
        finally:
            elapsed = time.time() - start
            self.timings[operation_name].append(elapsed)
    
    def record_confidence(self, species: str, confidence: float):
        """Record detection confidence score"""
        self.confidences[species].append(confidence)
    
    def record_detection(self, species: str):
        """Record species detection"""
        self.detections_count[species] += 1
    
    def record_accuracy(self, operation: str, accuracy: float):
        """Record accuracy metric"""
        self.accuracies[operation].append(accuracy)
    
    def record_classification_metrics(self, species: str, precision: float, recall: float, f1_score: float):
        """Record classification metrics for a species"""
        self.classification_metrics[species] = {
            'precision': precision,
            'recall': recall,
            'f1_score': f1_score
        }
    
    def get_classification_metrics(self, species: str = None) -> Dict:
        """Get classification metrics for a species or all species"""
        if species:
            return self.classification_metrics.get(species, {})
        else:
            return self.classification_metrics
    
    def get_timing_stats(self, operation_name: str) -> Dict[str, float]:
        """Get timing statistics for an operation"""
        if operation_name not in self.timings or not self.timings[operation_name]:
            return {}
        
        times = self.timings[operation_name]
        return {
            'count': len(times),
            'mean': statistics.mean(times),
            'min': min(times),
            'max': max(times),
            'median': statistics.median(times),
            'total': sum(times),
            'stdev': statistics.stdev(times) if len(times) > 1 else 0
        }
    
    def get_confidence_stats(self, species: str = None) -> Dict:
        """Get confidence statistics"""
        if species:
            if species not in self.confidences or not self.confidences[species]:
                return {}
            scores = self.confidences[species]
            return {
                'species': species,
                'count': len(scores),
                'mean': statistics.mean(scores),
                'min': min(scores),
                'max': max(scores),
                'median': statistics.median(scores),
                'stdev': statistics.stdev(scores) if len(scores) > 1 else 0
            }
        else:
            # Return stats for all species
            stats = {}
            for sp in self.confidences:
                scores = self.confidences[sp]
                stats[sp] = {
                    'count': len(scores),
                    'mean': statistics.mean(scores),
                    'min': min(scores),
                    'max': max(scores),
                    'median': statistics.median(scores),
                }
            return stats
    
    def get_detection_summary(self) -> Dict:
        """Get detection summary"""
        total_detections = sum(self.detections_count.values())
        return {
            'total': total_detections,
            'by_species': dict(self.detections_count),
            'unique_species': len(self.detections_count)
        }
    
    def get_session_duration(self) -> float:
        """Get total session duration in seconds"""
        return time.time() - self.session_start
    
    def print_report(self):
        """Print comprehensive metrics report"""
        print("\n" + "="*60)
        print("PERFORMANCE METRICS REPORT")
        print("="*60)
        
        # Session info
        duration = self.get_session_duration()
        print(f"\nSession Duration: {duration:.2f}s")
        
        # Timing metrics
        if self.timings:
            print("\n--- TIMING METRICS ---")
            for operation, times in self.timings.items():
                stats = self.get_timing_stats(operation)
                print(f"\n{operation}:")
                print(f"  Calls: {stats['count']}")
                print(f"  Mean:  {stats['mean']*1000:.2f}ms")
                print(f"  Min:   {stats['min']*1000:.2f}ms")
                print(f"  Max:   {stats['max']*1000:.2f}ms")
                print(f"  Total: {stats['total']:.2f}s")
                if stats['stdev'] > 0:
                    print(f"  Stdev: {stats['stdev']*1000:.2f}ms")
        
        # Detection metrics
        summary = self.get_detection_summary()
        if summary['total'] > 0:
            print("\n--- DETECTION SUMMARY ---")
            print(f"Total Detections: {summary['total']}")
            print(f"Unique Species: {summary['unique_species']}")
            print("\nDetections by Species:")
            for species, count in sorted(summary['by_species'].items(), key=lambda x: x[1], reverse=True):
                print(f"  {species}: {count}")
        
        # Confidence metrics
        conf_stats = self.get_confidence_stats()
        if conf_stats:
            print("\n--- CONFIDENCE STATISTICS ---")
            for species in sorted(conf_stats.keys()):
                stats = conf_stats[species]
                print(f"\n{species}:")
                print(f"  Samples: {stats['count']}")
                print(f"  Mean:    {stats['mean']:.4f} ({stats['mean']*100:.2f}%)")
                print(f"  Median:  {stats['median']:.4f} ({stats['median']*100:.2f}%)")
                print(f"  Range:   {stats['min']:.4f} - {stats['max']:.4f}")
        
        # Accuracy metrics
        if self.accuracies:
            print("\n--- ACCURACY METRICS ---")
            for operation, scores in self.accuracies.items():
                avg_accuracy = statistics.mean(scores)
                print(f"{operation}: {avg_accuracy*100:.2f}% ({len(scores)} samples)")
        
        # Classification metrics (Precision, Recall, F1-Score)
        if self.classification_metrics:
            print("\n--- CLASSIFICATION METRICS (by Species) ---")
            print(f"\n{'Species':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
            print("-" * 51)
            for species in sorted(self.classification_metrics.keys()):
                metrics = self.classification_metrics[species]
                precision = metrics.get('precision', 0)
                recall = metrics.get('recall', 0)
                f1 = metrics.get('f1_score', 0)
                print(f"{species:<15} {precision:<12.3f} {recall:<12.3f} {f1:<12.3f}")
            
            # Summary statistics
            if self.classification_metrics:
                precisions = [m.get('precision', 0) for m in self.classification_metrics.values()]
                recalls = [m.get('recall', 0) for m in self.classification_metrics.values()]
                f1s = [m.get('f1_score', 0) for m in self.classification_metrics.values()]
                
                print("-" * 51)
                print(f"{'Mean':<15} {statistics.mean(precisions):<12.3f} {statistics.mean(recalls):<12.3f} {statistics.mean(f1s):<12.3f}")
                print(f"{'Best':<15} {max(precisions):<12.3f} {max(recalls):<12.3f} {max(f1s):<12.3f}")
                print(f"{'Worst':<15} {min(precisions):<12.3f} {min(recalls):<12.3f} {min(f1s):<12.3f}")
        
        print("\n" + "="*60 + "\n")
    
    def save_report(self, filepath: str = "metrics_report.json"):
        """Save metrics to JSON file"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'session_duration': self.get_session_duration(),
            'timings': {
                op: {
                    'count': len(times),
                    'mean': statistics.mean(times),
                    'min': min(times),
                    'max': max(times),
                    'total': sum(times)
                }
                for op, times in self.timings.items()
            },
            'detections': self.get_detection_summary(),
            'confidences': self.get_confidence_stats(),
            'accuracies': {
                op: statistics.mean(scores)
                for op, scores in self.accuracies.items()
            },
            'classification_metrics': self.classification_metrics
        }
        
        with open(filepath, 'w') as f:
            json.dump(report, f, indent=2)
        print(f"Metrics report saved to {filepath}")


# Global metrics instance
METRICS = PerformanceMetrics()


def get_metrics() -> PerformanceMetrics:
    """Get global metrics instance"""
    return METRICS


def reset_metrics():
    """Reset all metrics"""
    global METRICS
    METRICS = PerformanceMetrics()
