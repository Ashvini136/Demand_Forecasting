# Use a lightweight Python image
FROM python:3.9-slim

# Set the working directory
WORKDIR /app

# Copy your app files into the container
COPY . /app

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose Streamlit's default port (optional but recommended)
EXPOSE 8501

# Default command to run the Streamlit app
CMD ["streamlit", "run", "main.py"]

