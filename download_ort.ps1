# Fetches the pinned ONNX Runtime (DirectML build), DirectML, the WebGPU plugin EP and the Vulkan
# loader into -Dest (default: this repo's root). The app's build.rs stages them next to every built
# executable (yojin_build::stage_runtime). Keep the list in sync with yojin_build::WINDOWS_LIBRARIES.
param([string]$Dest = $PSScriptRoot)
$ErrorActionPreference = "Stop"
$OrtVersion = "1.24.4"
$DirectMLVersion = "1.15.4"
# WebGPU plugin EP for ORT >= 1.24.4 (MIT); published as a Python wheel holding the native DLLs.
$WebGpuEpVersion = "0.5.0"
# Khronos Vulkan loader (LunarG Vulkan Runtime components, redistributable): Dawn's Vulkan backend.
$VulkanRtVersion = "1.4.341.0"
$Root = (New-Item -ItemType Directory -Force $Dest).FullName

function Get-Package([string]$Url, [string]$Name) {
    $zip = "$Root\$Name.zip"
    $dir = "$Root\${Name}_extracted"
    curl.exe -fL -o $zip $Url
    if ($LASTEXITCODE -ne 0) { throw "download failed: $Url" }
    Expand-Archive -Path $zip -DestinationPath $dir -Force
    Remove-Item -Path $zip -Force
    return $dir
}

Write-Host "ONNX Runtime (DirectML) $OrtVersion"
$dir = Get-Package "https://www.nuget.org/api/v2/package/Microsoft.ML.OnnxRuntime.DirectML/$OrtVersion" "onnxruntime"
Copy-Item "$dir\runtimes\win-x64\native\onnxruntime.dll" "$Root\onnxruntime.dll" -Force
Remove-Item $dir -Recurse -Force

Write-Host "DirectML $DirectMLVersion"
$dir = Get-Package "https://www.nuget.org/api/v2/package/Microsoft.AI.DirectML/$DirectMLVersion" "directml"
Copy-Item "$dir\bin\x64-win\DirectML.dll" "$Root\DirectML.dll" -Force
Remove-Item $dir -Recurse -Force

Write-Host "ONNX Runtime WebGPU EP $WebGpuEpVersion"
$release = Invoke-RestMethod "https://pypi.org/pypi/onnxruntime-ep-webgpu/$WebGpuEpVersion/json"
$wheel = $release.urls | Where-Object { $_.filename -like "*win_amd64.whl" } | Select-Object -First 1
if (-not $wheel) { throw "no win_amd64 wheel for onnxruntime-ep-webgpu $WebGpuEpVersion" }
$dir = Get-Package $wheel.url "webgpu_ep"
foreach ($dll in "onnxruntime_providers_webgpu.dll", "dxcompiler.dll") {
    Copy-Item "$dir\onnxruntime_ep_webgpu\$dll" "$Root\$dll" -Force
}
Remove-Item $dir -Recurse -Force

Write-Host "Vulkan Runtime $VulkanRtVersion"
$dir = Get-Package "https://sdk.lunarg.com/sdk/download/$VulkanRtVersion/windows/VulkanRT-X64-$VulkanRtVersion-Components.zip" "vulkan_rt"
Copy-Item "$dir\VulkanRT-X64-$VulkanRtVersion-Components\x64\vulkan-1.dll" "$Root\vulkan-1.dll" -Force
Remove-Item $dir -Recurse -Force

Write-Host "Done: onnxruntime.dll, DirectML.dll, onnxruntime_providers_webgpu.dll, dxcompiler.dll, vulkan-1.dll" -ForegroundColor Green
