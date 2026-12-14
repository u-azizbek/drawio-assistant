# Web UI with the rule-based back end (small image). For the language-model back end,
# build with: docker build --build-arg EXTRAS=ui,llm -t drawio-assistant .
FROM python:3.12-slim
ARG EXTRAS=ui
WORKDIR /app
COPY pyproject.toml README.md ./
COPY drawio_assistant ./drawio_assistant
RUN pip install --no-cache-dir ".[${EXTRAS}]"
COPY ui ./ui
EXPOSE 8501
CMD ["streamlit", "run", "ui/app_streamlit.py", "--server.address=0.0.0.0", "--server.port=8501"]
