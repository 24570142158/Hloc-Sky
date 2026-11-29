@echo off
setlocal
pushd "%~dp0" || exit /b 1
if /i "%CONDA_DEFAULT_ENV%"=="hloc-sky" if exist "%CONDA_PREFIX%\python.exe" goto active
where conda >nul 2>nul || goto missing
call conda run --no-capture-output -n hloc-sky python point_cloud_live.pyw
goto done
:active
"%CONDA_PREFIX%\python.exe" point_cloud_live.pyw
:done
set "rc=%errorlevel%"
if not "%rc%"=="0" pause
popd
exit /b %rc%
:missing
echo Conda not found. Run this launcher in an Anaconda or Miniforge Prompt.
echo See docs\conda-deployment.md to create the hloc-sky environment.
pause
popd
exit /b 1
