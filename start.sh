#!/usr/bin/env bash
#
# HealthCare — Diabetes Detector
# Start script to initialize venv, install requirements, and run Flask backend
#

set -e  # stop jika ada error

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

echo "---------------------------------------"
echo " 🔧 Membuat / Mengaktifkan virtual environment..."
echo "---------------------------------------"

# Create venv jika belum ada
if [ ! -d ".venv" ]; then
  python3 -m venv .venv
  echo "✔ Virtual environment dibuat."
else
  echo "✔ Virtual environment sudah ada."
fi

# Activate venv (Linux/macOS + Windows Git Bash)
if [[ "$OSTYPE" == "msys" || "$OSTYPE" == "win32" ]]; then
  source .venv/Scripts/activate
else
  source .venv/bin/activate
fi

echo "---------------------------------------"
echo " 📦 Menginstall dependencies..."
echo "---------------------------------------"

pip install --upgrade pip
pip install -r backend/requirements.txt

echo "---------------------------------------"
echo " 🚀 Menjalankan Flask App..."
echo "---------------------------------------"

export FLASK_APP=backend/app.py
export FLASK_ENV=development
python backend/app.py
