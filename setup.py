import subprocess, sys, os
from pathlib import Path

def run(cmd, desc):
    print(f"\n{'='*50}\n🔧 {desc}\n{'='*50}")
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print(f"❌ Failed: {desc}")
        sys.exit(1)
    print(f"✅ Done: {desc}")

def main():
    print("\n" + "⚡"*20)
    print("   PulseIQ Health Analytics — Setup")
    print("⚡"*20 + "\n")

   
    run(
        f"{sys.executable} -m pip install -r requirements.txt -q",
        "Installing dependencies"
    )

   
    run(f"{sys.executable} src/generate_data.py", "Generating synthetic health dataset")

   
    run(f"{sys.executable} src/train_model.py", "Training ML models")

    print("\n" + "="*50)
    print("✅ PulseIQ is ready!")
    print("\nTo start the dashboard, run:")
    print("   python dashboard/app.py")
    print("\nThen open: http://127.0.0.1:8050")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()