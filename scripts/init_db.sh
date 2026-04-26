#!/usr/bin/env bash
# ============================================================
# scripts/init_db.sh — PostgreSQL initialization
# ============================================================
# Runs inside the postgres container on first start.
# Creates database extensions and the mlflow schema.
# ============================================================
set -euo pipefail

echo "🔧  Initializing MLflow database..."

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    -- Enable useful extensions
    CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
    CREATE EXTENSION IF NOT EXISTS "pg_trgm";

    -- Grant privileges
    GRANT ALL PRIVILEGES ON DATABASE "$POSTGRES_DB" TO "$POSTGRES_USER";

    -- MLflow creates its schema on first server start;
    -- we just ensure the DB is ready and extensions are present.
EOSQL

echo "✅  Database initialized successfully"
