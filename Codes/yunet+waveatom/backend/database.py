import json
import os

DB_FILE = os.path.join(os.path.dirname(__file__), "..", "database", "users.json")


def load_db():

    if not os.path.exists(DB_FILE):
        return {}

    if os.path.getsize(DB_FILE) == 0:
        return {}

    try:
        with open(DB_FILE, "r") as f:
            return json.load(f)
    except:
        return {}


def save_db(data):

    with open(DB_FILE, "w") as f:
        json.dump(data, f, indent=4)