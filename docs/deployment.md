# Deployment Guide

## Quick Start (Development)

```bash
# 1. Copy environment template
cp .env.example .env

# 2. Start services
cd infrastructure/docker
docker compose up -d

# 3. Access
# API: http://localhost:8000/docs
# Dashboard: http://localhost:3000
```

## Production Deployment Checklist

### Required (Security)

| Item | Action | Why |
|------|--------|-----|
| **POSTGRES_PASSWORD** | Set strong random password | Default is `CHANGE_ME_IN_PRODUCTION` |
| **REDIS_PASSWORD** | Set password | Default is no auth (dev only) |
| **CORS_ORIGINS** | Set to your domain(s) | Default allows only localhost |
| **ENVIRONMENT=production** | Set in .env | Enables production defaults |
| **DEBUG=false** | Set in .env | Disables debug endpoints |

### Recommended (Security)

| Item | Action | Why |
|------|--------|-----|
| **JWT_SECRET** | Generate: `openssl rand -base64 32` | For API authentication |
| **API_KEY_SALT** | Generate random string | For API key hashing |
| **RATE_LIMIT_REQUESTS** | e.g., 100 | Per-window request limit |
| **RATE_LIMIT_WINDOW** | e.g., 60 | Window in seconds |
| **SENTRY_DSN** | Set if using Sentry | Error tracking |
| **JAEGER_ENDPOINT** | Set if using Jaeger | Distributed tracing |

### Infrastructure (Outside Application)

These are handled at the infrastructure layer (reverse proxy, Kubernetes, cloud provider):

| Component | Recommendation |
|-----------|----------------|
| **TLS/SSL** | Terminate at reverse proxy (nginx, Traefik, Cloudflare) |
| **Rate Limiting** | nginx `limit_req`, Cloudflare, or API Gateway |
| **CSP Headers** | nginx `add_header Content-Security-Policy` |
| **HSTS** | nginx `add_header Strict-Transport-Security` |
| **WAF** | Cloudflare, ModSecurity, or cloud provider WAF |
| **DDoS Protection** | Cloudflare, AWS Shield, etc. |

### Example Production `.env`

```bash
# Database
POSTGRES_PASSWORD=your-strong-random-password-here
DATABASE_URL=postgresql+asyncpg://aerial:${POSTGRES_PASSWORD}@db-host:5432/aerial

# Redis
REDIS_PASSWORD=your-redis-password
REDIS_URL=redis://:${REDIS_PASSWORD}@redis-host:6379/0

# Security
JWT_SECRET=your-32-char-base64-secret
API_KEY_SALT=your-random-salt
CORS_ORIGINS=https://api.yourdomain.com,https://dashboard.yourdomain.com
RATE_LIMIT_REQUESTS=100
RATE_LIMIT_WINDOW=60

# Environment
ENVIRONMENT=production
DEBUG=false
LOG_LEVEL=INFO

# Storage
STORAGE_LOCAL_PATH=/var/lib/aerial/uploads

# Observability
SENTRY_DSN=https://xxx@sentry.io/xxx
JAEGER_ENDPOINT=http://jaeger:14268/api/traces
METRICS_ENABLED=true
```

### Docker Compose Production Override

```yaml
# docker-compose.prod.yml
services:
  api:
    environment:
      - ENVIRONMENT=production
      - DEBUG=false
    deploy:
      resources:
        limits:
          memory: 2G
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  worker:
    deploy:
      replicas: 3
      resources:
        limits:
          memory: 4G
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]

  postgres:
    volumes:
      - pgdata:/var/lib/postgresql/data
    environment:
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}

  redis:
    command: redis-server --requirepass ${REDIS_PASSWORD}
    environment:
      REDIS_PASSWORD: ${REDIS_PASSWORD}
```

### Running Production

```bash
# 1. Prepare .env with production values
cp .env.example .env.prod
# Edit .env.prod with your values

# 2. Deploy
docker compose -f docker-compose.yml -f docker-compose.prod.yml --env-file .env.prod up -d

# 3. Verify
curl -f https://api.yourdomain.com/healthz
curl -f https://api.yourdomain.com/readyz
```

### Security Notes

The application follows secure defaults:

- **Database passwords**: Default to `CHANGE_ME_IN_PRODUCTION` - must be overridden
- **Redis password**: Optional by default, set in production
- **CORS**: Restrictive by default (localhost only), configure via `CORS_ORIGINS`
- **Credentials**: Never committed, always via environment variables
- **SQL Injection**: Protected by SQLAlchemy ORM parameterized queries
- **File Upload**: UUID filenames, extension validation, size limits
- **Error Handling**: Generic error messages in production, structured logs for debugging

### What's NOT Included (Infrastructure Responsibility)

The application does NOT include (deployer responsibility):

- TLS termination (use reverse proxy)
- Rate limiting (use nginx/Traefik/Cloudflare)
- CSP/HSTS headers (use reverse proxy)
- WAF/DDoS protection (use Cloudflare/AWS Shield)
- Authentication/Authorization (integrate with your identity provider)
- Secrets management (use Vault, Doppler, AWS Secrets Manager, etc.)

### Verification Commands

```bash
# Check configuration
docker compose exec api python -c "from aerial_api.config import settings; print(settings.cors_origins)"

# Test health endpoints
curl -f https://api.yourdomain.com/healthz
curl -f https://api.yourdomain.com/readyz

# Test CORS
curl -H "Origin: https://dashboard.yourdomain.com" \
     -H "Access-Control-Request-Method: POST" \
     -H "Access-Control-Request-Headers: Content-Type" \
     -X OPTIONS https://api.yourdomain.com/api/v1/jobs
```