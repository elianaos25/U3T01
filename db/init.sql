-- Se ejecuta una sola vez, al crear el volumen de PostgreSQL por primera vez.
-- Las tablas e índices los crea backend/database.py:init_db() (idempotente) para que
-- las dimensiones vector(D) salgan de las variables *_MODEL_DIM del .env.
CREATE EXTENSION IF NOT EXISTS vector;
