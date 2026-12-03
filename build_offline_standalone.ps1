# Project Imager — Build Fully Offline Zero-Setup Standalone Windows Bundle (.zip)
# Bundles Python + FastAPI + OpenCV + ONNX Runtime + WebView2 + React UI + ALL saved_datasets progress!
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "[1/4] Building production React frontend..." -ForegroundColor Cyan
Push-Location "$Root\frontend"
npm run build
Pop-Location

Write-Host "[2/4] Ensuring Windows app icon exists..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path "$Root\desktop" | Out-Null
if (-not (Test-Path "$Root\desktop\app_icon.ico")) {
    python -c "
from PIL import Image, ImageDraw
img = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle([8, 8, 248, 248], radius=56, fill=(14, 10, 18, 255), outline=(236, 72, 153, 255), width=10)
d.ellipse([54, 54, 202, 202], fill=(236, 72, 153, 255))
d.ellipse([86, 86, 170, 170], fill=(253, 242, 248, 235))
d.ellipse([108, 108, 148, 148], fill=(219, 39, 119, 255))
img.save('desktop/app_icon.ico', format='ICO', sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])
"
}

Write-Host "[3/4] Compiling self-contained offline standalone app (PyInstaller --onedir --windowed)..." -ForegroundColor Cyan
$DistOut = "$Root\dist_standalone"
if (Test-Path "$DistOut\ProjectImager") {
    Remove-Item -Recurse -Force "$DistOut\ProjectImager"
}

python -m PyInstaller --noconfirm --clean --onedir --windowed `
    --name "ProjectImager" `
    --icon "$Root\desktop\app_icon.ico" `
    --paths "$Root\backend" `
    --distpath "$DistOut" `
    --workpath "$Root\desktop\build_standalone" `
    --specpath "$Root\desktop" `
    --add-data "$Root\frontend\dist;frontend/dist" `
    --add-data "$Root\saved_datasets;saved_datasets" `
    --add-data "$Root\data\models\rbc_detector.onnx;data/models" `
    --collect-binaries "onnxruntime" `
    --collect-all "webview" `
    --hidden-import "onnxruntime.capi._pybind_state" `
    --hidden-import "h11" `
    --hidden-import "uvicorn.logging" `
    --hidden-import "uvicorn.loops" `
    --hidden-import "uvicorn.loops.asyncio" `
    --hidden-import "uvicorn.protocols" `
    --hidden-import "uvicorn.protocols.http" `
    --hidden-import "uvicorn.protocols.http.h11_impl" `
    --hidden-import "uvicorn.lifespan" `
    --hidden-import "uvicorn.lifespan.on" `
    --hidden-import "multipart" `
    --hidden-import "python_multipart" `
    --hidden-import "scipy.ndimage" `
    --exclude-module "onnxruntime.quantization" `
    --exclude-module "onnxruntime.transformers" `
    --exclude-module "onnxruntime.tools" `
    --exclude-module "onnxruntime.datasets" `
    --exclude-module "transformers" `
    --exclude-module "diffusers" `
    --exclude-module "datasets" `
    --exclude-module "tokenizers" `
    --exclude-module "librosa" `
    --exclude-module "soundfile" `
    --exclude-module "nltk" `
    --exclude-module "pandas" `
    --exclude-module "sympy" `
    --exclude-module "torch" `
    --exclude-module "torchvision" `
    --exclude-module "torchaudio" `
    --exclude-module "cellpose" `
    --exclude-module "timm" `
    --exclude-module "skimage" `
    --exclude-module "matplotlib" `
    --exclude-module "tkinter" `
    --exclude-module "pytest" `
    --exclude-module "IPython" `
    --exclude-module "jupyter" `
    --exclude-module "PyQt5" `
    --exclude-module "PyQt6" `
    --exclude-module "PySide6" `
    --exclude-module "wx" `
    "$Root\desktop_standalone.py"

Write-Host "[4/4] Packaging shareable zero-setup archive ProjectImager-Offline-Windows.zip..." -ForegroundColor Cyan
$ZipPath = "$Root\ProjectImager-Offline-Windows.zip"
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path "$DistOut\ProjectImager" -DestinationPath $ZipPath -CompressionLevel Optimal

$ZipMB = [math]::Round((Get-Item $ZipPath).Length / 1MB, 1)
Write-Host ""
Write-Host "DONE! Fully Offline Standalone App ready:" -ForegroundColor Green
Write-Host "  Folder: $DistOut\ProjectImager\ProjectImager.exe" -ForegroundColor Green
Write-Host "  Zip:    $ZipPath ($ZipMB MB)" -ForegroundColor Green
