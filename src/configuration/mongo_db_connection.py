import os
import sys

import certifi
import pymongo
from dotenv import load_dotenv

from src.constant.database import DATABASE_NAME
from src.constant.env_variable import (
    MONGODB_URL_KEY,
    MONGODB_URL_KEY_ALTERNATIVE,
)
from src.exception import SpamhamException


ca = certifi.where()
load_dotenv()


class MongoDBClient:
    client = None

    def __init__(
        self,
        database_name=DATABASE_NAME,
        mongo_db_url: str | None = None,
    ) -> None:
        try:
            if MongoDBClient.client is None:
                if mongo_db_url is None:
                    mongo_db_url = os.getenv(MONGODB_URL_KEY) or os.getenv(
                        MONGODB_URL_KEY_ALTERNATIVE
                    )
                if mongo_db_url is None:
                    raise Exception(
                        f"Environment key {MONGODB_URL_KEY} or {MONGODB_URL_KEY_ALTERNATIVE} is not set."
                    )
                MongoDBClient.client = pymongo.MongoClient(
                    mongo_db_url,
                    tlsCAFile=ca,
                    serverSelectionTimeoutMS=5000,
                    connect=True,
                )
                # Force an immediate connection check so invalid URIs fail fast.
                MongoDBClient.client.admin.command("ping")
            self.client = MongoDBClient.client
            self.database = self.client[database_name]
            self.database_name = database_name
        except Exception as e:
            raise SpamhamException(e, sys)

           

