
from backend.app.database.connection import engine, Base
from backend.app.database.models import Investigation


def initialize_database():

    Base.metadata.create_all(bind=engine)

    print("Database tables created successfully!")


if __name__ == "__main__":
    initialize_database()
