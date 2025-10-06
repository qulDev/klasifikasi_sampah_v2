#!/usr/bin/env python3
"""
Smart Waste Classification System - Launcher
Author: Rizqullah
"""

import subprocess
import sys
import os
from pathlib import Path
import webbrowser
import time

def run_command(command, description, background=False):
    """Run a command with proper error handling"""
    print(f"🚀 {description}...")

    if background:
        try:
            process = subprocess.Popen(command, shell=True)
            time.sleep(2)  # Give it time to start
            return process
        except Exception as e:
            print(f"❌ Error: {e}")
            return None
    else:
        try:
            result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
            print(f"✅ {description} completed successfully")
            return result
        except subprocess.CalledProcessError as e:
            print(f"❌ Error in {description}: {e}")
            print(f"Output: {e.stdout}")
            print(f"Error: {e.stderr}")
            return None

def main():
    """Main launcher function"""
    print("🗑️ Smart Waste Classification System - Launcher")
    print("=" * 60)

    # Change to project directory
    project_root = Path("/home/rizqullah/Development/PYTHON/klasifikasi_sampah_v2")
    os.chdir(project_root)

    print(f"📁 Working directory: {project_root}")

    # Activate virtual environment and run system test
    print("\n🧪 Running system test...")
    test_result = run_command(
        "source .venv/bin/activate && python test_system.py",
        "System test"
    )

    if test_result is None:
        print("❌ System test failed. Please check your installation.")
        return

    print("\n🌐 Starting web interface...")

    # Start Streamlit app in background
    streamlit_process = run_command(
        "source .venv/bin/activate && streamlit run app.py --server.port 8501 --server.address 0.0.0.0",
        "Streamlit web application",
        background=True
    )

    if streamlit_process:
        # Wait a moment for the server to start
        time.sleep(5)

        print("\n✅ Web application started successfully!")
        print("🌐 Access the application at: http://localhost:8501")
        print("\n📋 Available features:")
        print("  📸 Image Classification - Upload images for waste detection")
        print("  📊 Training Analytics - View model performance metrics")
        print("  ♻️  Waste Guide - Learn about proper disposal methods")
        print("  ℹ️  About - Project information and technical details")

        # Try to open browser
        try:
            print("\n🔗 Opening web browser...")
            webbrowser.open("http://localhost:8501")
        except:
            print("⚠️  Could not open browser automatically")

        print("\n🎮 Controls:")
        print("  Press Ctrl+C to stop the application")
        print("  The web interface will remain open until stopped")

        try:
            # Keep the script running while Streamlit is active
            print("\n⏳ Application running... (Press Ctrl+C to stop)")
            streamlit_process.wait()
        except KeyboardInterrupt:
            print("\n🛑 Stopping application...")
            streamlit_process.terminate()
            streamlit_process.wait()
            print("✅ Application stopped successfully")

    else:
        print("❌ Failed to start web application")
        print("💡 Try running manually: streamlit run app.py")

if __name__ == "__main__":
    main()
