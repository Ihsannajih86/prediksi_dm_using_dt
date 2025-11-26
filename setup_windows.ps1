# Diabetes Detector Setup Script for Windows
Write-Host "🚀 Setting up Diabetes Detector on Windows..." -ForegroundColor Green

# Step 1: Create virtual environment
Write-Host "`nStep 1: Creating virtual environment..." -ForegroundColor Yellow
python -m venv .venv

# Step 2: Activate virtual environment
Write-Host "`nStep 2: Activating virtual environment..." -ForegroundColor Yellow
.\.venv\Scripts\Activate.ps1

# Step 3: Install dependencies
Write-Host "`nStep 3: Installing dependencies..." -ForegroundColor Yellow
pip install Flask==3.0.2 Flask-CORS==4.0.0 pandas==2.2.2 numpy==1.26.4 scikit-learn==1.4.2 joblib==1.4.2

# Step 4: Check project structure
Write-Host "`nStep 4: Checking project structure..." -ForegroundColor Yellow
Write-Host "Current directory: $PWD"

# Check if required folders exist
$requiredFolders = @("backend", "backend/model", "backend/routes", "backend/data", "frontend")
foreach ($folder in $requiredFolders) {
    if (Test-Path $folder) {
        Write-Host "✅ Folder exists: $folder" -ForegroundColor Green
    } else {
        Write-Host "❌ Folder missing: $folder" -ForegroundColor Red
    }
}

# Step 5: Create __init__.py files
Write-Host "`nStep 5: Creating __init__.py files..." -ForegroundColor Yellow

# backend/__init__.py
@"
# This file makes the backend directory a Python package
"@ | Out-File -FilePath "backend\__init__.py" -Encoding utf8
Write-Host "✅ Created: backend\__init__.py" -ForegroundColor Green

# backend/model/__init__.py
@"
from .decision_tree_model import (
    train_and_save,
    load_model_bundle,
    predict_single,
    get_feature_names,
    get_model_info
)

__all__ = [
    "train_and_save",
    "load_model_bundle",
    "predict_single", 
    "get_feature_names",
    "get_model_info"
]
"@ | Out-File -FilePath "backend\model\__init__.py" -Encoding utf8
Write-Host "✅ Created: backend\model\__init__.py" -ForegroundColor Green

# backend/routes/__init__.py
@"
from .api_routes import api_bp
from .web_routes import web_bp

__all__ = ["api_bp", "web_bp", "register_routes"]

def register_routes(app):
    ""Register all blueprints on the given Flask app (idempotent).""
    
    # Pastikan kita tidak mendaftarkan blueprint dua kali
    if "api" not in app.blueprints:
        app.register_blueprint(api_bp)
    
    if "web" not in app.blueprints:
        app.register_blueprint(web_bp)
"@ | Out-File -FilePath "backend\routes\__init__.py" -Encoding utf8
Write-Host "✅ Created: backend\routes\__init__.py" -ForegroundColor Green

# Step 6: Check for dataset
Write-Host "`nStep 6: Checking for dataset..." -ForegroundColor Yellow
if (Test-Path "backend\data\diabetes.csv") {
    Write-Host "✅ Dataset found: backend\data\diabetes.csv" -ForegroundColor Green
    
    # Step 7: Train model
    Write-Host "`nStep 7: Training model..." -ForegroundColor Yellow
    python scripts\train_model.py
} else {
    Write-Host "❌ Dataset not found: backend\data\diabetes.csv" -ForegroundColor Red
    Write-Host "Please download diabetes.csv and place it in backend\data\" -ForegroundColor Yellow
}

# Step 8: Start application
Write-Host "`nStep 8: Starting application..." -ForegroundColor Yellow
Write-Host "🚀 Flask app will start at: http://127.0.0.1:8001" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop the server" -ForegroundColor Yellow
python backend\app.py