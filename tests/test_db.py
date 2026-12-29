from psycopg_pool import ConnectionPool

from app.config import settings


def test_database_connection() -> None:
    pool = ConnectionPool(conninfo=settings.database_url, open=True)
    try:
        with pool.connection() as connection:
            assert connection.execute("SELECT 1").fetchone() == (1,)
    finally:
        pool.close()