# 🚀 Deployment Guide - Smart Waste Classification System

## 📋 Overview

Panduan lengkap untuk deployment Smart Waste Classification System di berbagai environment, mulai dari development hingga production.

## 🏗️ Deployment Options

### 1. 💻 Local Development
### 2. 🐳 Docker Container
### 3. ☁️ Cloud Deployment
### 4. 📱 Edge Device Deployment

---

## 💻 Local Development Deployment

### Prerequisites
```bash
# System requirements
- Ubuntu 20.04+ / macOS 10.15+ / Windows 10+
- Python 3.8+
- CUDA 11.0+ (untuk GPU support)
- 8GB+ RAM
- 5GB+ storage space
```

### Quick Setup
```bash
# Clone repository
git clone <repository-url>
cd klasifikasi_sampah_v2

# Setup environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Verify installation
python test_system.py
```

### Configuration
```bash
# Edit configuration if needed
nano config.py  # Create if doesn't exist

# Environment variables
export CUDA_VISIBLE_DEVICES=0
export MODEL_PATH="models/resnet_waste_classifier_best.pth"
export CONFIDENCE_THRESHOLD=0.25
```

---

## 🐳 Docker Deployment

### Dockerfile
```dockerfile
FROM nvidia/cuda:12.1-runtime-ubuntu22.04

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-venv \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create necessary directories
RUN mkdir -p models outputs data/split

# Expose ports
EXPOSE 8501 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Default command
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Docker Compose
```yaml
# docker-compose.yml
version: '3.8'

services:
  waste-classification:
    build: .
    ports:
      - "8501:8501"
      - "8000:8000"
    volumes:
      - ./models:/app/models
      - ./data:/app/data
      - ./outputs:/app/outputs
    environment:
      - CUDA_VISIBLE_DEVICES=0
      - PYTHONPATH=/app
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    restart: unless-stopped
    
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx.conf:/etc/nginx/nginx.conf
      - ./ssl:/etc/nginx/ssl
    depends_on:
      - waste-classification
    restart: unless-stopped
```

### Build and Run
```bash
# Build Docker image
docker build -t waste-classification .

# Run with Docker Compose
docker-compose up -d

# Check logs
docker-compose logs -f waste-classification

# Scale services
docker-compose up -d --scale waste-classification=3
```

---

## ☁️ Cloud Deployment

### 🌊 Google Cloud Platform

#### Setup GCP Environment
```bash
# Install gcloud CLI
curl https://sdk.cloud.google.com | bash
exec -l $SHELL

# Authenticate
gcloud auth login
gcloud config set project YOUR_PROJECT_ID

# Enable required APIs
gcloud services enable \
    compute.googleapis.com \
    container.googleapis.com \
    cloudbuild.googleapis.com
```

#### Deploy to Google Cloud Run
```bash
# Build and push to Container Registry
gcloud builds submit --tag gcr.io/YOUR_PROJECT_ID/waste-classification

# Deploy to Cloud Run
gcloud run deploy waste-classification \
    --image gcr.io/YOUR_PROJECT_ID/waste-classification \
    --platform managed \
    --region us-central1 \
    --memory 4Gi \
    --cpu 2 \
    --max-instances 10 \
    --port 8501 \
    --allow-unauthenticated
```

#### Cloud Run Configuration
```yaml
# cloudbuild.yaml
steps:
  - name: 'gcr.io/cloud-builders/docker'
    args: ['build', '-t', 'gcr.io/$PROJECT_ID/waste-classification', '.']
  - name: 'gcr.io/cloud-builders/docker'
    args: ['push', 'gcr.io/$PROJECT_ID/waste-classification']
  - name: 'gcr.io/cloud-builders/gcloud'
    args:
      - 'run'
      - 'deploy'
      - 'waste-classification'
      - '--image'
      - 'gcr.io/$PROJECT_ID/waste-classification'
      - '--region'
      - 'us-central1'
      - '--platform'
      - 'managed'
      - '--memory'
      - '4Gi'
      - '--allow-unauthenticated'
```

### ☁️ AWS Deployment

#### ECS with Fargate
```json
// task-definition.json
{
  "family": "waste-classification",
  "networkMode": "awsvpc",
  "requiresCompatibilities": ["FARGATE"],
  "cpu": "2048",
  "memory": "4096",
  "executionRoleArn": "arn:aws:iam::ACCOUNT:role/ecsTaskExecutionRole",
  "containerDefinitions": [
    {
      "name": "waste-classification",
      "image": "ACCOUNT.dkr.ecr.REGION.amazonaws.com/waste-classification:latest",
      "portMappings": [
        {
          "containerPort": 8501,
          "protocol": "tcp"
        }
      ],
      "environment": [
        {
          "name": "CUDA_VISIBLE_DEVICES",
          "value": "0"
        }
      ],
      "logConfiguration": {
        "logDriver": "awslogs",
        "options": {
          "awslogs-group": "/ecs/waste-classification",
          "awslogs-region": "us-east-1",
          "awslogs-stream-prefix": "ecs"
        }
      }
    }
  ]
}
```

#### Deploy to ECS
```bash
# Build and push to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin ACCOUNT.dkr.ecr.us-east-1.amazonaws.com

docker build -t waste-classification .
docker tag waste-classification:latest ACCOUNT.dkr.ecr.us-east-1.amazonaws.com/waste-classification:latest
docker push ACCOUNT.dkr.ecr.us-east-1.amazonaws.com/waste-classification:latest

# Create ECS service
aws ecs create-service \
    --cluster waste-classification-cluster \
    --service-name waste-classification-service \
    --task-definition waste-classification:1 \
    --desired-count 2 \
    --launch-type FARGATE \
    --network-configuration "awsvpcConfiguration={subnets=[subnet-12345,subnet-67890],securityGroups=[sg-abcdef],assignPublicIp=ENABLED}"
```

### 🔵 Azure Deployment

#### Container Instances
```bash
# Create resource group
az group create --name waste-classification-rg --location eastus

# Deploy container
az container create \
    --resource-group waste-classification-rg \
    --name waste-classification \
    --image YOUR_REGISTRY/waste-classification:latest \
    --cpu 2 \
    --memory 4 \
    --ports 8501 \
    --environment-variables CUDA_VISIBLE_DEVICES=0 \
    --restart-policy Always
```

---

## 📱 Edge Device Deployment

### NVIDIA Jetson
```bash
# Install JetPack SDK
sudo apt update
sudo apt install nvidia-jetpack

# Install Python dependencies
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
pip3 install ultralytics opencv-python

# Optimize for Jetson
# Use TensorRT for inference acceleration
python3 optimize_for_jetson.py
```

### Raspberry Pi 4
```bash
# Install Raspberry Pi OS 64-bit
# Update system
sudo apt update && sudo apt upgrade -y

# Install dependencies
sudo apt install python3-pip python3-venv libgl1-mesa-glx
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Use CPU-only mode
export CUDA_VISIBLE_DEVICES=""
python3 improved_detection.py --device cpu
```

---

## 🔧 Production Configuration

### Environment Variables
```bash
# Production environment variables
export ENVIRONMENT=production
export LOG_LEVEL=INFO
export MODEL_PATH="/app/models/resnet_waste_classifier_best.pth"
export CONFIDENCE_THRESHOLD=0.3
export PROCESSING_INTERVAL=1.0
export MAX_CONCURRENT_REQUESTS=10
export REDIS_URL="redis://redis:6379"
export DATABASE_URL="postgresql://user:pass@db:5432/waste_db"
```

### Nginx Configuration
```nginx
# nginx.conf
upstream waste_classification {
    server waste-classification:8501;
}

server {
    listen 80;
    server_name your-domain.com;
    
    # Redirect HTTP to HTTPS
    return 301 https://$server_name$request_uri;
}

server {
    listen 443 ssl http2;
    server_name your-domain.com;
    
    ssl_certificate /etc/nginx/ssl/cert.pem;
    ssl_certificate_key /etc/nginx/ssl/key.pem;
    
    # Security headers
    add_header X-Frame-Options DENY;
    add_header X-Content-Type-Options nosniff;
    add_header X-XSS-Protection "1; mode=block";
    
    # Proxy to Streamlit
    location / {
        proxy_pass http://waste_classification;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        
        # WebSocket support for Streamlit
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
    }
    
    # Static files caching
    location /static/ {
        expires 1y;
        add_header Cache-Control "public, immutable";
    }
}
```

---

## 📊 Monitoring & Logging

### Prometheus Configuration
```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'waste-classification'
    static_configs:
      - targets: ['waste-classification:8000']
    metrics_path: '/metrics'
    scrape_interval: 5s
```

### Grafana Dashboard
```json
{
  "dashboard": {
    "title": "Waste Classification Monitoring",
    "panels": [
      {
        "title": "Request Rate",
        "type": "stat",
        "targets": [
          {
            "expr": "rate(http_requests_total[5m])"
          }
        ]
      },
      {
        "title": "Response Time",
        "type": "graph",
        "targets": [
          {
            "expr": "histogram_quantile(0.95, http_request_duration_seconds_bucket)"
          }
        ]
      },
      {
        "title": "GPU Utilization",
        "type": "graph",
        "targets": [
          {
            "expr": "gpu_utilization_percent"
          }
        ]
      }
    ]
  }
}
```

### Logging Configuration
```python
# logging_config.py
import logging
import sys

def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('/app/logs/app.log')
        ]
    )
    
    # Set specific loggers
    logging.getLogger('ultralytics').setLevel(logging.WARNING)
    logging.getLogger('torch').setLevel(logging.WARNING)
```

---

## 🔐 Security Considerations

### SSL/TLS Configuration
```bash
# Generate SSL certificate
openssl req -x509 -newkey rsa:4096 -keyout key.pem -out cert.pem -days 365 -nodes

# Or use Let's Encrypt
certbot --nginx -d your-domain.com
```

### Environment Security
```bash
# Use secrets management
# AWS Secrets Manager
aws secretsmanager create-secret --name waste-classification/api-key --secret-string "your-api-key"

# Kubernetes secrets
kubectl create secret generic waste-classification-secrets \
    --from-literal=api-key=your-api-key \
    --from-literal=db-password=your-db-password
```

### Network Security
```yaml
# Security groups (AWS)
SecurityGroup:
  Type: AWS::EC2::SecurityGroup
  Properties:
    GroupDescription: Waste Classification Security Group
    SecurityGroupIngress:
      - IpProtocol: tcp
        FromPort: 443
        ToPort: 443
        CidrIp: 0.0.0.0/0
      - IpProtocol: tcp
        FromPort: 80
        ToPort: 80
        CidrIp: 0.0.0.0/0
```

---

## 🚀 CI/CD Pipeline

### GitHub Actions
```yaml
# .github/workflows/deploy.yml
name: Deploy Waste Classification

on:
  push:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Set up Python
        uses: actions/setup-python@v4
        with:
          python-version: '3.8'
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
      - name: Run tests
        run: |
          python test_system.py

  build-and-deploy:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - name: Build Docker image
        run: |
          docker build -t waste-classification .
      - name: Deploy to production
        run: |
          # Deploy commands here
```

### GitLab CI
```yaml
# .gitlab-ci.yml
stages:
  - test
  - build
  - deploy

variables:
  DOCKER_IMAGE: $CI_REGISTRY_IMAGE:$CI_COMMIT_SHA

test:
  stage: test
  script:
    - pip install -r requirements.txt
    - python test_system.py

build:
  stage: build
  script:
    - docker build -t $DOCKER_IMAGE .
    - docker push $DOCKER_IMAGE

deploy:
  stage: deploy
  script:
    - kubectl set image deployment/waste-classification waste-classification=$DOCKER_IMAGE
  only:
    - main
```

---

## 📋 Deployment Checklist

### Pre-deployment
- [ ] System requirements verified
- [ ] Dependencies installed
- [ ] Model files available
- [ ] Configuration set
- [ ] Security measures implemented
- [ ] Monitoring configured
- [ ] Backup strategy defined

### Deployment
- [ ] Application deployed
- [ ] Health checks passing
- [ ] Load balancer configured
- [ ] SSL certificate installed
- [ ] Domain configured
- [ ] Firewall rules set

### Post-deployment
- [ ] Monitoring dashboards working
- [ ] Logs collecting properly
- [ ] Performance metrics normal
- [ ] Security scan completed
- [ ] Documentation updated
- [ ] Team notified

---

## 🔧 Troubleshooting

### Common Deployment Issues

#### Container Won't Start
```bash
# Check logs
docker logs waste-classification

# Common issues:
# - Missing model files
# - Incorrect permissions
# - Port conflicts
# - Memory limits

# Solutions:
docker run -it waste-classification /bin/bash
# Check file permissions, paths, environment variables
```

#### High Memory Usage
```bash
# Monitor memory
docker stats waste-classification

# Solutions:
# - Increase container memory limit
# - Optimize model size
# - Use model quantization
# - Implement batch processing
```

#### Slow Inference
```bash
# Check GPU utilization
nvidia-smi

# Solutions:
# - Verify CUDA is being used
# - Optimize batch size
# - Use TensorRT optimization
# - Check network bottlenecks
```

---

## 📊 Performance Tuning

### Production Optimizations
```python
# Model optimizations
import torch

# Enable optimizations
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

# Model compilation (PyTorch 2.0+)
model = torch.compile(model)

# Mixed precision
from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()
```

### Scaling Strategies
- **Horizontal Scaling**: Multiple container instances
- **Vertical Scaling**: Larger container resources  
- **Load Balancing**: Distribute requests evenly
- **Caching**: Redis for frequent requests
- **CDN**: Static asset delivery

---

*Deployment Guide last updated: October 6, 2025*
