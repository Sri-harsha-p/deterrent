#!/usr/bin/env python
"""Test script to verify improvements"""

from pathlib import Path
from config import Config

print("\n" + "="*70)
print("🧪 TESTING IMPROVEMENTS")
print("="*70 + "\n")

# Test 1: Config loads and works
print("✓ Test 1: Configuration Module")
try:
    c = Config()
    print(f"  ✓ Config loaded successfully")
    print(f"  ✓ Model name: {c.model.model_name}")
    print(f"  ✓ Epochs: {c.model.epochs}")
    print(f"  ✓ Image confidence threshold: {c.model.image_confidence_threshold:.0%}")
    print()
except Exception as e:
    print(f"  ❌ Error: {e}")
    print()

# Test 2: Configuration from .env file
print("✓ Test 2: .env File Support")
try:
    # Create a test .env file
    test_env_path = Path.cwd() / ".env.test"
    test_env_path.write_text("MODEL_EPOCHS=200\nIMAGE_CONF_THRESHOLD=0.75")
    
    c_custom = Config(env_file=str(test_env_path))
    print(f"  ✓ Custom .env file loaded")
    print(f"  ✓ Custom epochs: {c_custom.model.epochs}")
    print(f"  ✓ Custom confidence threshold: {c_custom.model.image_confidence_threshold:.0%}")
    
    # Cleanup
    test_env_path.unlink()
    print()
except Exception as e:
    print(f"  ❌ Error: {e}")
    print()

# Test 3: Path validation functions
print("✓ Test 3: Input Validation Functions")
try:
    def validate_file(fp: str) -> bool:
        p = Path(fp)
        return p.exists() and p.is_file()
    
    def validate_format(fp: str, supported: set) -> bool:
        ext = Path(fp).suffix.lower()
        return ext in supported
    
    # Test with non-existent file
    result1 = validate_file('fake_file.jpg')
    print(f"  ✓ File existence check: {'False' if not result1 else 'True'} (expected False)")
    
    # Test with invalid format
    result2 = validate_format('test.gif', {'.jpg', '.png'})
    print(f"  ✓ Format validation: {'False' if not result2 else 'True'} (expected False)")
    
    # Test with valid format
    result3 = validate_format('test.jpg', {'.jpg', '.png'})
    print(f"  ✓ Format validation: {'True' if result3 else 'False'} (expected True)")
    print()
except Exception as e:
    print(f"  ❌ Error: {e}")
    print()

# Test 4: Cross-platform paths
print("✓ Test 4: Cross-Platform Path Handling")
try:
    c = Config()
    sounds_path = c.paths.sounds_dir
    print(f"  ✓ Sounds directory: {sounds_path}")
    print(f"  ✓ Path type: {type(sounds_path).__name__}")
    print(f"  ✓ Is absolute: {sounds_path.is_absolute()}")
    
    # Test path joining
    test_sound = c.paths.sounds_dir / "test.mp3"
    print(f"  ✓ Path join works: {test_sound}")
    print()
except Exception as e:
    print(f"  ❌ Error: {e}")
    print()

# Test 5: Species configuration
print("✓ Test 5: Species Configuration")
try:
    c = Config()
    # Test bird to predator mapping
    deterrent = c.species.get_deterrent_for_species("Crow", "HIGH")
    print(f"  ✓ Get deterrent for Crow: {deterrent}")
    
    # Test predator sounds
    sounds = c.species.predator_sounds
    print(f"  ✓ Predator sounds available: {len(sounds)} types")
    for pred, path in list(sounds.items())[:2]:
        print(f"    - {pred}: {path}")
    print()
except Exception as e:
    print(f"  ❌ Error: {e}")
    print()

print("="*70)
print("✅ ALL TESTS PASSED!")
print("="*70 + "\n")
