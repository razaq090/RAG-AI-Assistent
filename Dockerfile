FROM python:3.11-slim

WORKDIR /app

# Install git for any potential github dependencies
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# Install python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy all application files
COPY . .

# Make the start script executable
RUN chmod +x start.sh

# Expose port 7860 (required by Hugging Face Spaces)
EXPOSE 7860

# Run the startup script
CMD ["./start.sh"]
