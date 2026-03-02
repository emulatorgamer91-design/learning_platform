#!/usr/bin/env python3
"""
Video Learning Platform - Installation Script
Checks dependencies and installs missing packages.
"""

import sys
import subprocess
import platform

def check_python_version():
    """Check if Python version is 3.8 or higher"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print(f"❌ Python 3.8+ required, found {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    return True

def check_ffmpeg():
    """Check if ffmpeg is installed"""
    try:
        result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True)
        if result.returncode == 0:
            version = result.stdout.split('\n')[0]
            print(f"✓ FFmpeg found: {version}")
            return True
    except FileNotFoundError:
        pass
    print("❌ FFmpeg not found. Please install ffmpeg:")
    print("   Windows: https://ffmpeg.org/download.html#build-windows")
    print("   macOS: brew install ffmpeg")
    print("   Linux: sudo apt install ffmpeg")
    return False

def install_requirements():
    """Install Python packages"""
    print("\n📦 Installing Python dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def check_gpu():
    """Check for GPU availability"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✓ GPU detected: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA version: {torch.version.cuda}")
            return True
        else:
            print("⚠ No GPU detected, will use CPU (slower)")
            return False
    except ImportError:
        print("⚠ PyTorch not installed yet")
        return False

def main():
    print("=" * 60)
    print("Video Learning Platform - Installation")
    print("=" * 60)
    print(f"Platform: {platform.system()} {platform.release()}")
    print()
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Check ffmpeg
    has_ffmpeg = check_ffmpeg()
    
    # Check GPU
    print("\nChecking GPU...")
    has_gpu = check_gpu()
    
    # Install requirements
    if not install_requirements():
        sys.exit(1)
    
    # Check GPU again after install
    if not has_gpu:
        check_gpu()
    
    print("\n" + "=" * 60)
    print("✅ Installation complete!")
    print("=" * 60)
    
    if not has_ffmpeg:
        print("\n⚠️  Warning: FFmpeg is required but not installed.")
        print("   Please install ffmpeg before running the application.")
    
    print("\nTo start the application:")
    print("  python start.py")
    print("\nOr on Windows, run: start.bat")

if __name__ == '__main__':
    main()
