#!/bin/bash
# Development environment setup script for Aerial AI Platform

set -e

echo " Setting up Aerial AI Platform development environment..."

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check prerequisites
check_command() {
    if ! command -v $1 &> /dev/null; then
        echo -e "${RED} $1 is not installed${NC}"
        return 1
    else
        echo -e "${GREEN} $1 found${NC}"
        return 0
    fi
}

echo "Checking prerequisites..."
check_command docker
check_command docker-compose
check_command python3.11
check_command node
check_command uv

# Create .env file if not exists
if [ ! -f .env ]; then
    echo -e "${YELLOW}Creating .env file from template...${NC}"
    cat > .env << EOF
# Database
POSTGRES_PASSWORD=aerial

# API
DATABASE_URL=postgresql+asyncpg://aerial:aerial@localhost:5432/aerial
REDIS_URL=redis://localhost:6379/0
ENVIRONMENT=development
LOG_LEVEL=DEBUG
STORAGE_LOCAL_PATH=/data/uploads

# AI Engine
MODEL_PATH=/models
INFERENCE_DEVICE=cuda:0

# Dashboard
NEXT_PUBLIC_API_URL=http://localhost:8000
NEXT_PUBLIC_WS_URL=ws://localhost:8000
EOF
    echo -e "${GREEN}Created .env file${NC}"
fi

# Create data directories
mkdir -p data/uploads data/models

# Download sample models if not present
if [ ! -f data/models/yolov11m.pt ]; then
    echo -e "${YELLOW}Downloading YOLOv11m model...${NC}"
    python3 -c "
from ultralytics import YOLO
model = YOLO('yolov11m.pt')
model.save('data/models/yolov11m.pt')
print('Model saved to data/models/yolov11m.pt')
"
fi

# Start services
echo -e "${GREEN}Starting Docker services...${NC}"
cd infrastructure/docker
docker-compose up -d postgres redis

# Wait for services
echo -e "${YELLOW}Waiting for services to be healthy...${NC}"
sleep 10

# Initialize database
echo -e "${GREEN}Database initialized via init.sql${NC}"

# Start API and Worker
echo -e "${GREEN}Starting API and Worker...${NC}"
docker-compose up -d api worker

# Install dashboard dependencies
echo -e "${GREEN}Installing dashboard dependencies...${NC}"
cd ../../dashboard
npm install

echo -e "${GREEN} Development environment ready!${NC}"
echo ""
echo "Services:"
echo "  - PostgreSQL: localhost:5432"
echo "  - Redis: localhost:6379"
echo "  - API: http://localhost:8000"
echo "  - API Docs: http://localhost:8000/docs"
echo "  - Dashboard: http://localhost:3000 (run 'npm run dev' in dashboard/)"
echo ""
echo "To start dashboard: cd dashboard && npm run dev"
echo "To view logs: docker-compose -f infrastructure/docker/docker-compose.yml logs -f"
echo "To stop: docker-compose -f infrastructure/docker/docker-compose.yml down"