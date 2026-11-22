# deploy/

Deployment and orchestration only: Docker Compose, CI/CD helpers, and later infra (Terraform/K8s).
Dockerfiles live next to each project, not here.

## Local multi-service runs

```bash
docker compose -f deploy/docker-compose.yml up
```

## Adding a project

Add a service to `docker-compose.yml` that builds from the repo root
(`context: ..`) using the project's own Dockerfile, so `shared/` is included.
