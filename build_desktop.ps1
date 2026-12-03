# Project Imager — Build Native Windows Desktop App (ProjectImager.exe)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

Write-Host "[1/3] Building production React frontend..." -ForegroundColor Cyan
Push-Location "$Root\frontend"
npm run build
Pop-Location

Write-Host "[2/3] Generating Project Imager Windows app icon (.ico)..." -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path "$Root\desktop" | Out-Null
python -c "
from PIL import Image, ImageDraw
img = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
d = ImageDraw.Draw(img)
d.rounded_rectangle([8, 8, 248, 248], radius=56, fill=(14, 10, 18, 255), outline=(236, 72, 153, 255), width=10)
d.ellipse([54, 54, 202, 202], fill=(236, 72, 153, 255))
d.ellipse([86, 86, 170, 170], fill=(253, 242, 248, 235))
d.ellipse([108, 108, 148, 148], fill=(219, 39, 119, 255))
img.save('desktop/app_icon.ico', format='ICO', sizes=[(256,256),(128,128),(64,64),(48,48),(32,32),(16,16)])
print('Generated desktop/app_icon.ico')
"

Write-Host "[3/3] Compiling ProjectImager.exe (PyInstaller --onefile --windowed)..." -ForegroundColor Cyan
python -m PyInstaller --noconfirm --clean --onefile --windowed `
    --name "ProjectImager" `
    --icon "$Root\desktop\app_icon.ico" `
    --distpath "$Root" `
    --workpath "$Root\desktop\build" `
    --specpath "$Root\desktop" `
    "$Root\desktop_launcher.py"

Write-Host ""
Write-Host "DONE! Native desktop app ready at: $Root\ProjectImager.exe" -ForegroundColor Green
