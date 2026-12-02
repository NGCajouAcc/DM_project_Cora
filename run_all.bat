@echo off
REM Reproduce every result of the report on Windows (Command Prompt): double-click or run run_all.bat
REM Stops at the first failing step, like set -e in run_all.sh.
cd /d "%~dp0"

python scripts\download_data.py || goto :fail
python -m pytest -q tests || goto :fail
python experiments\exp1_citation_recommendation.py || goto :fail
python experiments\exp2_topic_ranking.py || goto :fail
python experiments\make_tables_figures.py || goto :fail
python experiments\make_pipeline_figure.py || goto :fail
echo All done: results\ and figures\
exit /b 0

:fail
echo.
echo FAILED at the step above (exit code %errorlevel%).
exit /b 1
