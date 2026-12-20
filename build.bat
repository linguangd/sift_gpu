@echo off
if not exist build mkdir build
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set CUDA=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.4
cl /nologo /O2 /std:c++17 /EHsc /openmp /MD /DNDEBUG ^
   src\main.cpp src\sift_cpu.cpp src\sift_gpu.cpp ^
   /I"%CUDA%\include" /Fe:build\siftbench.exe /Fo:build\ ^
   /link /LIBPATH:"%CUDA%\lib\x64" nvrtc.lib cuda.lib gdiplus.lib
if errorlevel 1 exit /b 1
echo BUILD_OK