from psycopg_pool import ConnectionPool

from app.config import settings


pool = ConnectionPool(conninfo=settings.database_url, open=False)