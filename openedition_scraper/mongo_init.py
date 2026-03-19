from openedition_scraper.db import MongoBackend


def main():
    backend = MongoBackend()
    backend.ping()
    backend.ensure_indexes()
    backend.close()
    print("MongoDB is reachable and indexes are ready.")


if __name__ == "__main__":
    main()
