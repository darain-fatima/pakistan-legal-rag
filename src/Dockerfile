# Step 1: Base image select karein (Python 3.11 slim light aur stable hai)
FROM python:3.11-slim

# Step 2: Working directory set karein container ke andar
WORKDIR /app

# Step 3: Zaroori system packages install karein (C++ compiler FAISS ke liye zaroori hai)
RUN apt-get update && apt-get install -y \
    build-essential \
    software-properties-common \
    git \
    && rm -rf /var/lib/apt/lists/*

# Step 4: requirements.txt copy karein aur python packages install karein
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Step 5: Apne project ka baki sara code container me copy karein
COPY . .

# Step 6: Streamlit ka default port 8501 expose karein
EXPOSE 8501

# Step 7: Streamlit app ko run karne ki command
ENTRYPOINT ["streamlit", "run", "src/app.py", "--server.port=8501", "--server.address=0.0.0.0"]