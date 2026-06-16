# Use an official, lightweight Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Install basic system utilities required for runtime stability
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy your local project folders into the container's working directory
COPY models/ ./models/
COPY src/ ./src/

# Expose the default network port Streamlit listens on
EXPOSE 8501

# Configure environmental variables to stop Streamlit from checking for updates
ENV STREAMLIT_SERVER_HEADLESS=true
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_ADDRESS=0.0.0.0

# Set the active running context directory to src so paths map seamlessly
WORKDIR /app/src

# Launch the Streamlit dashboard on container boot
CMD ["streamlit", "run", "dashboard.py"]