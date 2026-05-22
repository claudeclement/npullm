# npullm Windows Setup Script
# Installs Intel NPU drivers, OpenVINO runtime, and npullm
# Run as Administrator: powershell -ExecutionPolicy Bypass -File setup-windows.ps1

param(
    [switch]$SkipNpuDrivers,
    [switch]$SkipOpenVino,
    [switch]$SkipPython,
    [switch]$InstallInWSL,
    [string]$WslDistro = "",
    [string]$InstallPath = "$env:USERPROFILE\.npullm"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

function Write-Status($msg) {
    Write-Host "`n=== $msg ===" -ForegroundColor Cyan
}

function Write-Success($msg) {
    Write-Host "[OK] $msg" -ForegroundColor Green
}

function Write-Warning2($msg) {
    Write-Host "[WARN] $msg" -ForegroundColor Yellow
}

function Write-Error2($msg) {
    Write-Host "[ERROR] $msg" -ForegroundColor Red
}

function Test-Administrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    return $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

# Check admin privileges
if (-not (Test-Administrator)) {
    Write-Error2 "This script must be run as Administrator."
    Write-Host "Right-click PowerShell and select 'Run as Administrator'" -ForegroundColor Red
    exit 1
}

# ============================================================
# Step 1: Check Intel NPU
# ============================================================
Write-Status "Checking Intel NPU"

$npuDetected = $false
try {
    $npus = Get-WmiObject -Class "Win32_DeviceGuard" -ErrorAction SilentlyContinue
    $npus = Get-CimInstance -ClassName "Win32_PnPEntity" -Filter "Name LIKE '%NPU%' OR Name LIKE '%Neural%' OR Name LIKE '%Intel%AI%'" -ErrorAction SilentlyContinue
    
    if ($npus) {
        Write-Host "  Found: $($npus[0].Name)" -ForegroundColor Green
        $npuDetected = $true
    }
} catch {
    Write-Warning2 "Could not query NPU: $_"
}

# Also check via Device Manager for NPU devices
try {
    $npuDevices = Get-PnpDevice -Class "Processor" -ErrorAction SilentlyContinue | 
        Where-Object { $_.FriendlyName -match "NPU|Neural|Intel.*Ultra" }
    if ($npuDevices) {
        Write-Host "  NPU Device: $($npuDevices[0].FriendlyName)" -ForegroundColor Green
        $npuDetected = $true
    }
} catch {}

if (-not $npuDetected) {
    Write-Warning2 "Intel NPU not detected. This utility is optimized for Intel Core Ultra with AI Boost."
    Write-Host "  Make sure you have an Intel Core Ultra (Series 2) processor." -ForegroundColor Yellow
    Write-Host "  https://www.intel.com/content/www/us/en/products/docs/processors/core-ultra/overview.html" -ForegroundColor Gray
}

# ============================================================
# Step 2: Install Intel NPU Driver (if needed)
# ============================================================
if (-not $SkipNpuDrivers) {
    Write-Status "Intel NPU Driver"
    
    # Check if Intel AI Boost driver is installed
    $npuDriverInstalled = $false
    try {
        $drivers = Get-WmiObject -Class "Win32_PnPSignedDriver" -ErrorAction SilentlyContinue |
            Where-Object { $_.DeviceName -match "NPU|Neural|intelnpu" }
        if ($drivers) {
            Write-Success "Intel NPU driver found: $($drivers[0].DeviceName)"
            $npuDriverInstalled = $true
        }
    } catch {}

    if (-not $npuDriverInstalled) {
        Write-Host "`n  Intel NPU driver not found. Installing..." -ForegroundColor Yellow
        
        # Download Intel NPU driver from Intel's official source
        $driverUrl = "https://downloadmirror.intel.com/863338/DriverNpuW1126A00.exe"
        $driverPath = "$env:TEMP\Intel_NPU_Driver.exe"
        
        Write-Host "  Downloading Intel NPU driver..." -ForegroundColor Gray
        try {
            Invoke-WebRequest -Uri $driverUrl -OutFile $driverPath -UseBasicParsing
            Write-Success "Driver downloaded"
            
            Write-Host "  Installing driver (this may take a few minutes)..." -ForegroundColor Gray
            Start-Process -FilePath $driverPath -ArgumentList "/s" -Wait -NoNewWindow
            Write-Success "Intel NPU driver installed"
            Write-Host "  Please reboot your system." -ForegroundColor Yellow
        } catch {
            Write-Warning2 "Could not auto-install driver: $_"
            Write-Host @"
  Manual installation required:
  1. Visit: https://www.intel.com/content/www/us/en/download/center/
  2. Search for "Intel AI Boost Driver" or "Intel NPU Driver"
  3. Download and install the latest version for Windows 11
  4. Reboot after installation
"@ -ForegroundColor Yellow
        }
    }
}

# ============================================================
# Step 3: Install OpenVINO Runtime
# ============================================================
if (-not $SkipOpenVino) {
    Write-Status "OpenVINO Runtime"
    
    $openvinoInstalled = $false
    
    # Check if OpenVINO is already installed via pip
    try {
        $pipList = pip list 2>&1
        if ($pipList -match "openvino") {
            Write-Success "OpenVINO already installed via pip"
            $openvinoInstalled = $true
        }
    } catch {}

    # Check system-wide installation
    $openvinoPaths = @(
        "C:\Program Files\Intel\OpenVINO",
        "$env:LOCALAPPDATA\Programs\OpenVINO",
        "$env:ProgramFiles\OpenVINO"
    )
    
    foreach ($path in $openvinoPaths) {
        if (Test-Path $path) {
            Write-Success "OpenVINO found at: $path"
            $openvinoInstalled = $true
            break
        }
    }

    if (-not $openvinoInstalled) {
        Write-Host "`n  Installing OpenVINO Runtime..." -ForegroundColor Yellow
        
        # Download OpenVINO runtime
        $ovVersion = "2024.6.0"
        $ovUrl = "https://storage.openvino.intel.com/releases/2024.6/archive/openvino_pcie_2024.6.0.17297.67c333799713_win_x86_64.exe"
        $ovPath = "$env:TEMP\openvino_installer.exe"
        
        Write-Host "  Downloading OpenVINO Runtime $ovVersion..." -ForegroundColor Gray
        try {
            Invoke-WebRequest -Uri $ovUrl -OutFile $ovPath -UseBasicParsing
            Write-Success "OpenVINO downloaded"
            
            Write-Host "  Installing OpenVINO..." -ForegroundColor Gray
            $installDir = "$env:LOCALAPPDATA\OpenVINO"
            $proc = Start-Process -FilePath $ovPath -ArgumentList "/s /D=$installDir" -Wait -NoNewWindow -PassThru
            
            if ($proc.ExitCode -eq 0) {
                Write-Success "OpenVINO Runtime installed to: $installDir"
            } else {
                Write-Warning2 "OpenVINO installer returned exit code: $($proc.ExitCode)"
            }
        } catch {
            Write-Warning2 "Could not auto-install OpenVINO: $_"
            Write-Host @"
  Manual installation:
  1. Visit: https://docs.openvino.ai/2024/get-started/install-openvino.html
  2. Download the Windows .exe installer
  3. Run the installer
  4. Add to PATH: C:\Users\$env:USERNAME\AppData\Local\OpenVINO\bin
"@ -ForegroundColor Yellow
        }
    }
}

# ============================================================
# Step 4: Python Check
# ============================================================
Write-Status "Python Environment"

$pythonInstalled = $false
$pythonPath = ""

try {
    $pythonPath = (Get-Command python3 -ErrorAction SilentlyContinue).Source
    if ($pythonPath) {
        $version = python3 --version 2>&1
        Write-Success "Python found: $version ($pythonPath)"
        $pythonInstalled = $true
    }
} catch {}

if (-not $pythonInstalled) {
    try {
        $pythonPath = (Get-Command python -ErrorAction SilentlyContinue).Source
        if ($pythonPath) {
            $version = python --version 2>&1
            Write-Success "Python found: $version ($pythonPath)"
            $pythonInstalled = $true
        }
    } catch {}
}

if (-not $pythonInstalled -and -not $SkipPython) {
    Write-Host "`n  Python not found. Installing via Windows Package Manager..." -ForegroundColor Yellow
    
    try {
        $winget = Get-Command winget -ErrorAction SilentlyContinue
        if ($winget) {
            winget install --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
            Write-Success "Python installed via winget"
            $pythonInstalled = $true
        } else {
            Write-Warning2 "winget not available. Install Python 3.10+ manually."
        }
    } catch {
        Write-Warning2 "Could not install Python: $_"
    }
}

# ============================================================
# Step 5: Setup npullm
# ============================================================
Write-Status "Setting up npullm"

# Create install directory
if (-not (Test-Path $InstallPath)) {
    New-Item -ItemType Directory -Path $InstallPath -Force | Out-Null
    Write-Success "Created install directory: $InstallPath"
}

# Determine if we're in WSL
$isWSL = $false
try {
    $wslDistro = wsl --list --quiet 2>&1
    if ($LASTEXITCODE -eq 0) {
        $isWSL = $true
    }
} catch {}

if ($isWSL -or $InstallInWSL) {
    Write-Host "`n  Installing in WSL..." -ForegroundColor Gray
    
    # If WslDistro is specified, use it
    $distroArg = ""
    if ($WslDistro) {
        $distroArg = "-d $WslDistro"
    }
    
    # Copy repository to WSL
    $wsldist = $WslDistro
    if (-not $wsldist) {
        $wsldist = (wsl --list --quiet 2>&1 | Select-Object -First 1).Trim()
    }
    
    if ($wsldist) {
        $wslInstallDir = "/home/$env:USERNAME/repos/npu"
        
        Write-Host "  Copying files to WSL..." -ForegroundColor Gray
        wsl $distroArg -- bash -c "mkdir -p $wslInstallDir && cp -r /mnt/c/Users/$env:USERNAME/repos/npu/* $wslInstallDir/ 2>/dev/null || true"
        
        Write-Host "  Installing npullm in WSL..." -ForegroundColor Gray
        wsl $distroArg -- bash -c "cd $wslInstallDir && pip3 install -e . 2>&1"
        
        if ($LASTEXITCODE -eq 0) {
            Write-Success "npullm installed in WSL"
            Write-Host "  Run: wsl npullm serve" -ForegroundColor Green
        } else {
            Write-Warning2 "WSL installation had issues. Try manually in WSL:"
            Write-Host "    cd /home/\$USER/repos/npu && pip3 install -e ." -ForegroundColor Yellow
        }
    } else {
        Write-Warning2 "No WSL distribution found. Install WSL first: wsl --install"
    }
} else {
    Write-Host @"

npullm is designed to run in WSL2 on Windows.

Setup steps:
1. Open WSL2 terminal (Ubuntu)
2. Run: cd /home/\$USER/repos/npu
3. Run: pip3 install -e .
4. Run: npullm serve

Or run this script with -InstallInWSL flag from Windows PowerShell.

"@ -ForegroundColor Cyan
}

# ============================================================
# Step 6: Verification
# ============================================================
Write-Status "Verification"

$allGood = $true

if ($pythonInstalled) {
    Write-Success "Python: OK"
} else {
    Write-Error2 "Python: NOT FOUND"
    $allGood = $false
}

if ($npuDetected) {
    Write-Success "Intel NPU: DETECTED"
} else {
    Write-Warning2 "Intel NPU: NOT DETECTED (may need driver install + reboot)"
}

if ($openvinoInstalled) {
    Write-Success "OpenVINO: INSTALLED"
} else {
    Write-Warning2 "OpenVINO: NOT INSTALLED"
}

Write-Host ""
if ($allGood) {
    Write-Success "Setup complete! Run 'npullm serve' to start the server."
} else {
    Write-Host "Some components are missing. Follow the prompts above to install them." -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Reboot if you installed NPU drivers"
Write-Host "  2. Open WSL2 terminal"
Write-Host "  3. cd /home/\$USER/repos/npu"
Write-Host "  4. pip3 install -e ."
Write-Host "  5. npullm serve"
Write-Host "  6. npullm pull llama3.1"
Write-Host "  7. npullm run llama3.1 'Hello!'"
Write-Host ""
