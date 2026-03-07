#!/usr/bin/env python3
"""
Video Learning Platform - Startup Script
Starts the Flask backend server and opens the web interface.
"""

import os
import sys
import subprocess

# ── Auto-select the virtual-environment Python ─────────────────────────────
# The .venv has the correct numpy (2.x), torch (2.10), and all other
# dependencies.  If we're not already running inside it, restart immediately
# with the .venv Python so every package uses the same consistent environment
# (avoids numpy ABI conflicts with dtw, etc.).
_venv_python = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            '.venv', 'Scripts', 'python.exe')
if os.path.exists(_venv_python):
    _cur = os.path.abspath(sys.executable).lower().replace('\\', '/')
    _venv = os.path.abspath(_venv_python).lower().replace('\\', '/')
    if _cur != _venv:
        sys.exit(subprocess.run([_venv_python] + sys.argv).returncode)
# ───────────────────────────────────────────────────────────────────────────

# Default Hugging Face cache location for this app (can be overridden by env vars)
_default_hf_home = r"D:\HF"
if not os.environ.get("HF_HOME"):
    os.environ["HF_HOME"] = _default_hf_home

_default_hf_hub = os.path.join(os.environ["HF_HOME"], "hub")
if not os.environ.get("HUGGINGFACE_HUB_CACHE"):
    os.environ["HUGGINGFACE_HUB_CACHE"] = _default_hf_hub
if not os.environ.get("HF_HUB_CACHE"):
    os.environ["HF_HUB_CACHE"] = _default_hf_hub

os.makedirs(os.environ["HF_HOME"], exist_ok=True)
os.makedirs(os.environ["HUGGINGFACE_HUB_CACHE"], exist_ok=True)

import webbrowser
import time
from pathlib import Path

def check_dependencies():
    """Check if required dependencies are installed"""
    try:
        import flask
        import flask_cors
        import deep_translator
        print("✓ Flask dependencies found")
    except ImportError:
        print("✗ Required dependencies missing. Installing...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Dependencies installed")

def main():
    """Main startup function"""
    print("=" * 60)
    print("Video Learning Platform")
    print("=" * 60)
    
    # Check dependencies
    check_dependencies()
    
    # Import after ensuring dependencies
    from app import app
    
    # Get port from environment or use default
    port = int(os.environ.get('PORT', 5000))
    
    # Start server in a thread
    from threading import Thread
    
    def run_server():
        print(f"\n🚀 Starting server on http://localhost:{port}")
        app.run(
            host='0.0.0.0',
            port=port,
            debug=False,
            use_reloader=False,
            threaded=True,
        )
    
    server_thread = Thread(target=run_server, daemon=True)
    server_thread.start()
    
    # Wait a moment for server to start
    time.sleep(2)
    
    # Open browser
    url = f"http://localhost:{port}"
    print(f"🌐 Opening browser at {url}")
    webbrowser.open(url)
    
    print("\n✅ Server is running!")
    print(f"   URL: {url}")
    print("\nPress Ctrl+C to stop the server\n")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down server...")
        sys.exit(0)

if __name__ == '__main__':
    main()
