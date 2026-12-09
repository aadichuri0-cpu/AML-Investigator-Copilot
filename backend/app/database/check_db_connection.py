from sqlalchemy import text
from backend.app.database.connection import engine

try:
    with engine.connect() as connection:
        result = connection.execute(text("SELECT DATABASE()"))
        print("Connected to:", result.scalar())
        print("MySQL connection successful!")

except Exception as error:
    print("Database connection failed:", error)