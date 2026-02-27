# -*- coding: utf-8 -*-
"""
Configuration Module for Bird Deterrent System
Centralized settings management with .env file support
"""

import os
from pathlib import Path
from typing import Dict, Optional

# ==================== LOAD ENVIRONMENT VARIABLES ====================

def load_env_file(env_path = None):
    """
    Load environment variables from .env file
    
    Args:
        env_path: Path to .env file. Defaults to .env in current directory
    
    Returns:
        Dictionary of environment variables
    """
    env_dict = {}
    
    if env_path is None:
        env_path = Path.cwd() / ".env"
    else:
        env_path = Path(env_path)
    
    if env_path.exists():
        try:
            with open(str(env_path), 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#') and '=' in line:
                        key, value = line.split('=', 1)
                        env_dict[key.strip()] = value.strip()
            print(f"✓ Loaded configuration from {env_path}")
        except Exception as e:
            print(f"⚠️  Warning: Could not load .env file: {e}")
    
    return env_dict


def get_env(key: str, default: str = "") -> str:
    """Get environment variable with fallback"""
    return os.getenv(key, default)


# ==================== ROBOFLOW CONFIGURATION ====================

class RoboflowConfig:
    """Roboflow API configuration"""
    
    def __init__(self, env_dict: Optional[Dict[str, str]] = None):
        self.env_dict = env_dict or {}
    
    @property
    def api_key(self) -> str:
        """Roboflow API key"""
        return self.env_dict.get("ROBOFLOW_API_KEY", "0alwAjaqZBErGsKO4yBJ")
    
    @property
    def workspace(self) -> str:
        """Roboflow workspace name"""
        return self.env_dict.get("ROBOFLOW_WORKSPACE", "puspendu-ai-vision-workspace")
    
    @property
    def project(self) -> str:
        """Roboflow project name"""
        return self.env_dict.get("ROBOFLOW_PROJECT", "birds-detection-uem1j")
    
    @property
    def version(self) -> int:
        """Dataset version"""
        return int(self.env_dict.get("ROBOFLOW_VERSION", "1"))


# ==================== MODEL CONFIGURATION ====================

class ModelConfig:
    """Model training and inference configuration"""
    
    def __init__(self, env_dict: Optional[Dict[str, str]] = None):
        self.env_dict = env_dict or {}
    
    @property
    def epochs(self) -> int:
        """Training epochs"""
        return int(self.env_dict.get("MODEL_EPOCHS", "100"))
    
    @property
    def batch_size(self) -> int:
        """Training batch size"""
        return int(self.env_dict.get("MODEL_BATCH_SIZE", "16"))
    
    @property
    def img_size(self) -> int:
        """Image size for model"""
        return int(self.env_dict.get("MODEL_IMG_SIZE", "640"))
    
    @property
    def model_name(self) -> str:
        """Model name for saving"""
        return self.env_dict.get("MODEL_NAME", "improved_bird_model")
    
    @property
    def image_confidence_threshold(self) -> float:
        """Confidence threshold for image detection"""
        return float(self.env_dict.get("IMAGE_CONF_THRESHOLD", "0.5"))
    
    @property
    def audio_confidence_threshold(self) -> float:
        """Confidence threshold for audio detection"""
        return float(self.env_dict.get("AUDIO_CONF_THRESHOLD", "0.25"))


# ==================== LOCATION CONFIGURATION ====================

class LocationConfig:
    """Geographic location for BirdNET filtering"""
    
    def __init__(self, env_dict: Optional[Dict[str, str]] = None):
        self.env_dict = env_dict or {}
    
    @property
    def latitude(self) -> float:
        """Default latitude (Bangalore, India)"""
        return float(self.env_dict.get("DEFAULT_LATITUDE", "12.9716"))
    
    @property
    def longitude(self) -> float:
        """Default longitude (Bangalore, India)"""
        return float(self.env_dict.get("DEFAULT_LONGITUDE", "77.5946"))
    
    @property
    def location_name(self) -> str:
        """Location name for display"""
        return self.env_dict.get("LOCATION_NAME", "Bangalore, India")


# ==================== PATH CONFIGURATION ====================

class PathConfig:
    """Cross-platform path configuration"""
    
    def __init__(self, env_dict: Optional[Dict[str, str]] = None, base_dir: Optional[Path] = None):
        self.env_dict = env_dict or {}
        self.base_dir = base_dir or Path.cwd()
    
    @property
    def sounds_dir(self) -> Path:
        """Directory containing predator sound files"""
        custom = self.env_dict.get("SOUNDS_DIR")
        if custom:
            return Path(custom)
        return self.base_dir / "sounds"
    
    @property
    def models_dir(self) -> Path:
        """Directory containing trained models"""
        custom = self.env_dict.get("MODELS_DIR")
        if custom:
            return Path(custom)
        return self.base_dir / "runs" / "detect"
    
    @property
    def dataset_dir(self) -> Path:
        """Directory containing training dataset"""
        custom = self.env_dict.get("DATASET_DIR")
        if custom:
            return Path(custom)
        return self.base_dir / "BIRDS-DETECTION-1"
    
    @property
    def test_data_dir(self) -> Path:
        """Directory containing test data"""
        custom = self.env_dict.get("TEST_DATA_DIR")
        if custom:
            return Path(custom)
        return self.base_dir / "test_data"
    
    def ensure_dirs_exist(self) -> bool:
        """Create necessary directories if they don't exist"""
        try:
            self.sounds_dir.mkdir(parents=True, exist_ok=True)
            self.models_dir.mkdir(parents=True, exist_ok=True)
            return True
        except Exception as e:
            print(f"⚠️  Warning: Could not create directories: {e}")
            return False


# ==================== BIRD SPECIES CONFIGURATION ====================

class SpeciesConfig:
    """Bird species and predator mappings"""
    
    DEFAULT_BIRD_PREDATOR_MAP = {
        'Crow': 'Eagle',
        'Pigeon': 'Hawk',
        'Sparrow': 'Kite',
        'Myna': 'Hawk',
        'Kingfisher': 'Eagle',
        'Peacock': 'Eagle',
        'Owl': 'Eagle',
        'House Crow': 'Eagle',
        'Rock Pigeon': 'Hawk',
    }
    
    DEFAULT_PREDATOR_SOUNDS = {
        'Eagle': 'Aquila fasciata.mp3',
        'Hawk': 'Accipiter badius.mp3',
        'Kite': 'black kite.mp3',
        'Buzzard': 'Crested Honey Buzzard.mp3',
    }
    
    def __init__(self, env_dict: Optional[Dict[str, str]] = None, paths: Optional[PathConfig] = None):
        self.env_dict = env_dict or {}
        self.paths = paths or PathConfig()
    
    @property
    def bird_predator_map(self) -> Dict[str, str]:
        """Get bird to predator mapping"""
        return self.DEFAULT_BIRD_PREDATOR_MAP
    
    @property
    def predator_sounds(self) -> Dict[str, Path]:
        """Get predator sound file paths"""
        sounds = {}
        for predator, filename in self.DEFAULT_PREDATOR_SOUNDS.items():
            sounds[predator] = self.paths.sounds_dir / filename
        return sounds
    
    def get_deterrent_for_species(self, species: str, threat_level: str = "MEDIUM") -> str:
        """
        Get appropriate deterrent for a bird species
        
        Args:
            species: Bird species name
            threat_level: Threat level (HIGH, MEDIUM, LOW)
        
        Returns:
            Predator name to use as deterrent
        """
        # Try exact match first
        if species in self.bird_predator_map:
            return self.bird_predator_map[species]
        
        # Try partial match (e.g., extract genus from scientific name)
        for key, value in self.bird_predator_map.items():
            if key.lower() in species.lower() or species.lower() in key.lower():
                return value
        
        # Default based on threat level
        if threat_level == "HIGH":
            return "Eagle"
        else:
            return "Hawk"


# ==================== MAIN CONFIGURATION CLASS ====================

class Config:
    """
    Main configuration class combining all sub-configs
    Supports fallback to .env file for overrides
    """
    
    def __init__(self, env_file: Optional[str] = None, base_dir: Optional[Path] = None):
        """
        Initialize configuration
        
        Args:
            env_file: Optional path to .env configuration file
            base_dir: Optional base directory for relative paths
        """
        self.base_dir = base_dir or Path.cwd()
        
        # Load environment variables from .env file if provided
        env_dict = load_env_file(env_file) if env_file else {}
        
        # Initialize sub-configs
        self.roboflow = RoboflowConfig(env_dict)
        self.model = ModelConfig(env_dict)
        self.location = LocationConfig(env_dict)
        self.paths = PathConfig(env_dict, self.base_dir)
        self.species = SpeciesConfig(env_dict, self.paths)
    
    def validate(self) -> tuple[bool, list[str]]:
        """
        Validate configuration completeness
        
        Returns:
            Tuple of (is_valid, list_of_warnings)
        """
        warnings = []
        
        # Check paths exist
        if not self.paths.sounds_dir.exists():
            warnings.append(f"Sounds directory not found: {self.paths.sounds_dir}")
        
        if not self.paths.models_dir.exists():
            warnings.append(f"Models directory not found: {self.paths.models_dir}")
        
        # Check if sound files exist
        for predator, sound_path in self.species.predator_sounds.items():
            if not sound_path.exists():
                warnings.append(f"Sound file not found for {predator}: {sound_path}")
        
        is_valid = len(warnings) == 0
        return is_valid, warnings
    
    def print_summary(self):
        """Print configuration summary for debugging"""
        print("\n" + "="*70)
        print("📋 CONFIGURATION SUMMARY")
        print("="*70)
        
        print("\n🌐 Roboflow Configuration:")
        print(f"   API Key: {self.roboflow.api_key[:8]}...{self.roboflow.api_key[-4:]}")
        print(f"   Workspace: {self.roboflow.workspace}")
        print(f"   Project: {self.roboflow.project}")
        print(f"   Version: {self.roboflow.version}")
        
        print("\n🤖 Model Configuration:")
        print(f"   Name: {self.model.model_name}")
        print(f"   Epochs: {self.model.epochs}")
        print(f"   Batch Size: {self.model.batch_size}")
        print(f"   Image Size: {self.model.img_size}x{self.model.img_size}")
        print(f"   Image Confidence Threshold: {self.model.image_confidence_threshold:.0%}")
        print(f"   Audio Confidence Threshold: {self.model.audio_confidence_threshold:.0%}")
        
        print("\n📍 Location Configuration:")
        print(f"   Location: {self.location.location_name}")
        print(f"   Latitude: {self.location.latitude}")
        print(f"   Longitude: {self.location.longitude}")
        
        print("\n📁 Path Configuration:")
        print(f"   Sounds Dir: {self.paths.sounds_dir}")
        print(f"   Models Dir: {self.paths.models_dir}")
        print(f"   Dataset Dir: {self.paths.dataset_dir}")
        print(f"   Test Data Dir: {self.paths.test_data_dir}")
        
        print("\n🦅 Species Configuration:")
        print(f"   Bird Species: {len(self.species.bird_predator_map)} mapped")
        print(f"   Predator Sounds: {len(self.species.predator_sounds)} available")
        
        is_valid, warnings = self.validate()
        if warnings:
            print("\n⚠️  Configuration Warnings:")
            for warning in warnings:
                print(f"   • {warning}")
        else:
            print("\n✓ Configuration valid!")
        
        print("="*70 + "\n")


# ==================== EXAMPLE .ENV FILE ====================
"""
Example .env file format (save as .env in project root):

# Roboflow Configuration
ROBOFLOW_API_KEY=0alwAjaqZBErGsKO4yBJ
ROBOFLOW_WORKSPACE=puspendu-ai-vision-workspace
ROBOFLOW_PROJECT=birds-detection-uem1j
ROBOFLOW_VERSION=1

# Model Configuration
MODEL_EPOCHS=100
MODEL_BATCH_SIZE=16
MODEL_IMG_SIZE=640
MODEL_NAME=improved_bird_model
IMAGE_CONF_THRESHOLD=0.5
AUDIO_CONF_THRESHOLD=0.25

# Location Configuration (default: Bangalore, India)
DEFAULT_LATITUDE=12.9716
DEFAULT_LONGITUDE=77.5946
LOCATION_NAME=Bangalore, India

# Path Configuration (optional, uses defaults if not set)
# SOUNDS_DIR=/path/to/sounds
# MODELS_DIR=/path/to/models
# DATASET_DIR=/path/to/dataset
# TEST_DATA_DIR=/path/to/test_data
"""


if __name__ == "__main__":
    # Example usage
    print("\n🔧 Configuration Module - Example Usage\n")
    
    # Load with defaults
    print("1. Creating config with defaults:")
    config = Config()
    config.print_summary()
    
    # Load from custom .env file
    print("\n2. Creating config from .env file:")
    print("   (Place a .env file in current directory)")
    config_with_env = Config(env_file=".env")
    config_with_env.print_summary()
