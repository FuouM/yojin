# Fetches the pinned ONNX Runtime (DirectML build), DirectML, the WebGPU plugin EP and the Vulkan
# loader into -Dest (default: this repo's root). The app's build.rs stages them next to every built
# executable (yojin_build::stage_runtime). Keep the list in sync with yojin_build::WINDOWS_LIBRARIES.
# Each component's license and third-party notices go to -Dest\runtime-licenses\<library>\, for
# apps to ship next to the DLLs.
param([string]$Dest = $PSScriptRoot)
$ErrorActionPreference = "Stop"
$OrtVersion = "1.24.4"
$DirectMLVersion = "1.15.4"
# WebGPU plugin EP for ORT >= 1.24.4 (MIT); published as a Python wheel holding the native DLLs.
# The wheel's D3D12\ folder (preview Agility SDK, active only in Windows Developer Mode) is left out on purpose.
$WebGpuEpVersion = "0.6.0"
# Khronos Vulkan loader (LunarG Vulkan Runtime components, redistributable): Dawn's Vulkan backend.
$VulkanRtVersion = "1.4.341.0"
# DirectX Shader Compiler commit of the wheel's dxcompiler.dll (its ProductVersion), for its license texts.
$DxcCommit = "b4711839e"
$Root = (New-Item -ItemType Directory -Force $Dest).FullName
$Licenses = Join-Path $Root "runtime-licenses"
if (Test-Path $Licenses) { Remove-Item $Licenses -Recurse -Force }

function Save-License([string]$Library, [string[]]$Files) {
    $dir = New-Item -ItemType Directory -Force (Join-Path $Licenses $Library)
    foreach ($f in $Files) { Copy-Item $f $dir -Force }
}

function Get-Package([string]$Url, [string]$Name) {
    $zip = "$Root\$Name.zip"
    $dir = "$Root\${Name}_extracted"
    # -sS: no progress meter on stderr (Windows PowerShell stops on native stderr under redirection).
    curl.exe -fsSL -o $zip $Url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $Url" }
    # tar.exe (Windows 10+) reads zips; Expand-Archive fails on some Windows PowerShell 5 installs.
    New-Item -ItemType Directory -Force $dir | Out-Null
    tar.exe -xf $zip -C $dir
    if ($LASTEXITCODE -ne 0) { throw "extract failed: $Url" }
    Remove-Item -Path $zip -Force
    return $dir
}

Write-Host "ONNX Runtime (DirectML) $OrtVersion"
$dir = Get-Package "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/$OrtVersion" "onnxruntime"
Copy-Item "$dir\runtimes\win-x64\native\onnxruntime.dll" "$Root\onnxruntime.dll" -Force
Save-License "onnxruntime" "$dir\LICENSE", "$dir\ThirdPartyNotices.txt"
Remove-Item $dir -Recurse -Force

Write-Host "DirectML $DirectMLVersion"
$dir = Get-Package "https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML/$DirectMLVersion" "directml"
Copy-Item "$dir\bin\x64-win\DirectML.dll" "$Root\DirectML.dll" -Force
Save-License "DirectML" "$dir\LICENSE.txt", "$dir\ThirdPartyNotices.txt"
Remove-Item $dir -Recurse -Force

Write-Host "ONNX Runtime WebGPU EP $WebGpuEpVersion"
$release = Invoke-RestMethod "https://pypi.org/pypi/onnxruntime-ep-webgpu/$WebGpuEpVersion/json"
$wheel = $release.urls | Where-Object { $_.filename -like "*win_amd64.whl" } | Select-Object -First 1
if (-not $wheel) { throw "no win_amd64 wheel for onnxruntime-ep-webgpu $WebGpuEpVersion" }
$dir = Get-Package $wheel.url "webgpu_ep"
foreach ($dll in "onnxruntime_providers_webgpu.dll", "dxcompiler.dll") {
    Copy-Item "$dir\onnxruntime_ep_webgpu\$dll" "$Root\$dll" -Force
}
Save-License "onnxruntime_providers_webgpu" (Get-ChildItem "$dir\onnxruntime_ep_webgpu-*.dist-info\licenses\*").FullName
Remove-Item $dir -Recurse -Force

Write-Host "DirectX Shader Compiler licenses ($DxcCommit)"
$dxcVersion = (Get-Item "$Root\dxcompiler.dll").VersionInfo.ProductVersion
if ($dxcVersion -notmatch "\($DxcCommit\)") { throw "dxcompiler.dll is $dxcVersion, not commit ${DxcCommit}: update `$DxcCommit" }
$dxc = New-Item -ItemType Directory -Force (Join-Path $Licenses "dxcompiler")
foreach ($f in "LICENSE.TXT", "ThirdPartyNotices.txt") {
    curl.exe -fsSL -o "$dxc\$f" "https://raw.githubusercontent.com/microsoft/DirectXShaderCompiler/$DxcCommit/$f"
    if ($LASTEXITCODE -ne 0) { throw "download failed: DirectXShaderCompiler $f" }
}

Write-Host "Vulkan Runtime $VulkanRtVersion"
$dir = Get-Package "https://sdk.lunarg.com/sdk/download/$VulkanRtVersion/windows/VulkanRT-X64-$VulkanRtVersion-Components.zip" "vulkan_rt"
Copy-Item "$dir\VulkanRT-X64-$VulkanRtVersion-Components\x64\vulkan-1.dll" "$Root\vulkan-1.dll" -Force
Save-License "vulkan-1" "$dir\VulkanRT-X64-$VulkanRtVersion-Components\VulkanRT-License.txt"
Remove-Item $dir -Recurse -Force

Write-Host "Done: onnxruntime.dll, DirectML.dll, onnxruntime_providers_webgpu.dll, dxcompiler.dll, vulkan-1.dll; licenses in $Licenses" -ForegroundColor Green
